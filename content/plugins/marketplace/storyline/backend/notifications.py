from .core_bridge import NotificationTypeSpec

WAITING = "storyline.waiting"

TYPES = (
    NotificationTypeSpec(
        key=WAITING,
        label="Storyline: waiting on you",
        description="An agent updated a storyline and there is something for you to review.",
        category="plugin",
        default_enabled=True,
        admin_only=False,
    ),
)
