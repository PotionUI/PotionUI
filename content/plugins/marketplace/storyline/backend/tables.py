from . import core_bridge

COLUMNS = {
    "storylines": """
        id TEXT PRIMARY KEY,
        owner_user_id TEXT NOT NULL,
        title TEXT NOT NULL,
        brief TEXT NOT NULL DEFAULT '',
        aspect TEXT NOT NULL DEFAULT '16:9',
        width INTEGER,
        height INTEGER,
        created_by_kind TEXT NOT NULL,
        created_by_label TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    """,
    "storyline_blocks": """
        id TEXT PRIMARY KEY,
        storyline_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        title TEXT NOT NULL,
        intent TEXT NOT NULL DEFAULT '',
        duration_ms INTEGER NOT NULL,
        approved_at TEXT,
        approved_by TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    """,
    "storyline_frames": """
        id TEXT PRIMARY KEY,
        storyline_id TEXT NOT NULL,
        block_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        role TEXT NOT NULL,
        label TEXT NOT NULL DEFAULT '',
        current_revision_id TEXT
    """,
    "storyline_revisions": """
        id TEXT PRIMARY KEY,
        storyline_id TEXT NOT NULL,
        subject_kind TEXT NOT NULL,
        subject_id TEXT NOT NULL,
        number INTEGER NOT NULL,
        output_id TEXT,
        library_item_id TEXT,
        generation_id TEXT,
        media_type TEXT NOT NULL,
        width INTEGER,
        height INTEGER,
        duration_ms INTEGER,
        url TEXT,
        thumbnail_url TEXT,
        seed INTEGER,
        state TEXT NOT NULL,
        candidate_group TEXT,
        candidate_state TEXT,
        message TEXT,
        addresses TEXT NOT NULL DEFAULT '[]',
        created_by_kind TEXT NOT NULL,
        created_by_label TEXT NOT NULL,
        created_at TEXT NOT NULL
    """,
    "storyline_clips": """
        id TEXT PRIMARY KEY,
        storyline_id TEXT NOT NULL,
        title TEXT NOT NULL DEFAULT '',
        block_ids TEXT NOT NULL,
        current_revision_id TEXT,
        approved_at TEXT,
        approved_by TEXT,
        created_at TEXT NOT NULL
    """,
    "storyline_comments": """
        id TEXT PRIMARY KEY,
        storyline_id TEXT NOT NULL,
        subject_kind TEXT NOT NULL,
        subject_id TEXT NOT NULL,
        revision_id TEXT,
        parent_id TEXT,
        pin TEXT,
        time_start_ms INTEGER,
        time_end_ms INTEGER,
        text TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'open',
        addressed_revision_id TEXT,
        author_kind TEXT NOT NULL,
        author_label TEXT NOT NULL,
        author_user_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        resolved_at TEXT,
        resolved_by TEXT
    """,
    "storyline_activity": """
        id TEXT PRIMARY KEY,
        storyline_id TEXT NOT NULL,
        actor_kind TEXT NOT NULL,
        actor_label TEXT NOT NULL,
        verb TEXT NOT NULL,
        summary TEXT NOT NULL,
        subject_kind TEXT,
        subject_id TEXT,
        created_at TEXT NOT NULL
    """,
}

TABLE_NAMES = tuple(COLUMNS)

ADDED_COLUMNS = (("storyline_revisions", "rejected_reason", "TEXT"),)

INDEXES = (
    ("idx_storylines_owner", "storylines", "owner_user_id, updated_at"),
    ("idx_storyline_blocks_storyline", "storyline_blocks", "storyline_id, position"),
    ("idx_storyline_frames_block", "storyline_frames", "block_id, position"),
    ("idx_storyline_frames_storyline", "storyline_frames", "storyline_id"),
    ("idx_storyline_revisions_subject", "storyline_revisions", "subject_kind, subject_id, number"),
    ("idx_storyline_revisions_storyline", "storyline_revisions", "storyline_id"),
    ("idx_storyline_revisions_generation", "storyline_revisions", "generation_id"),
    ("idx_storyline_clips_storyline", "storyline_clips", "storyline_id"),
    ("idx_storyline_comments_storyline", "storyline_comments", "storyline_id, created_at"),
    ("idx_storyline_comments_subject", "storyline_comments", "subject_kind, subject_id"),
    ("idx_storyline_activity_storyline", "storyline_activity", "storyline_id, created_at"),
)


def create_tables() -> None:
    with core_bridge.database().get_cursor() as cursor:
        for name, columns in COLUMNS.items():
            cursor.execute(f"CREATE TABLE IF NOT EXISTS {name} ({columns})")
        for table, column, column_type in ADDED_COLUMNS:
            cursor.execute(f"PRAGMA table_info({table})")
            if column not in {row["name"] for row in cursor.fetchall()}:
                cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")
        for index, table, columns in INDEXES:
            cursor.execute(f"CREATE INDEX IF NOT EXISTS {index} ON {table} ({columns})")
