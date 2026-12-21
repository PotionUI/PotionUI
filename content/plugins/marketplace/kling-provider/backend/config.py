from typing import ClassVar, Optional

from pydantic import Field

from src.plugin_api.cloud import CloudBackendConfig

DEFAULT_BASE_URL = "https://api-singapore.klingai.com"


class KlingConfig(CloudBackendConfig):
    driver: str = Field(default="cloud.kling")
    base_url: str = Field(
        default=DEFAULT_BASE_URL,
        title="API address",
        description="Change only to reach Kling through a proxy, for example https://proxy.example.",
    )
    timeout_seconds: int = Field(
        default=3600,
        ge=60,
        le=14400,
        title="Timeout (seconds)",
        description="Longest a single video or picture may take before PotionUI stops waiting. Long clips and 4K take the longest.",
    )
    max_parallel: int = Field(
        default=3,
        ge=1,
        le=32,
        title="Parallel jobs",
        description="How many generations this backend runs at the same time. Kling limits how many jobs your account may run at once, depending on your plan.",
    )

    engine_label: ClassVar[Optional[str]] = "Kling AI"
    api_key_source: ClassVar[str] = "Created in the Kling AI developer console under API Keys."
