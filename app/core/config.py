from functools import lru_cache
import sys

from pydantic import Field, PrivateAttr, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


# Two queued 512 x 512 float planes can take ~48 s at 350 kbit/s. Engine.IO
# pings share that queue. The WebSocket layer must not close it first.
VIEWER_PING_TIMEOUT = 60
WEBSOCKET_PING_TIMEOUT = VIEWER_PING_TIMEOUT + 5


class Settings(BaseSettings):
    # Only the packaged loopback entry point sets this process-local marker.
    _frozen_reader: bool = PrivateAttr(default=False)

    @property
    def defer_desktop_vtk(self) -> bool:
        # In-process macOS OpenGL requires the Cocoa main thread.
        return self._frozen_reader and (self.vtk_render_process_enabled or sys.platform != "darwin")

    app_name: str = Field(default="DicomVision Server", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    cors_origins: list[str] = Field(default_factory=list, alias="CORS_ORIGINS")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    local_ai_python_path: str | None = Field(default=None, alias="LOCAL_AI_PYTHON_PATH")
    local_ai_weights_path: str | None = Field(default=None, alias="LOCAL_AI_WEIGHTS_PATH")
    local_ai_timeout_seconds: float = Field(default=3600, gt=0, allow_inf_nan=False, alias="LOCAL_AI_TIMEOUT_SECONDS")
    local_ai_probe_timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False, alias="LOCAL_AI_PROBE_TIMEOUT_SECONDS")
    local_ai_capability: SecretStr | None = Field(default=None, alias="LOCAL_AI_CAPABILITY", repr=False)
    local_ai_allowed_origins: list[str] = Field(default=[], alias="LOCAL_AI_ALLOWED_ORIGINS")
    local_ai_allow_null_origin: bool = Field(default=False, alias="LOCAL_AI_ALLOW_NULL_ORIGIN")
    vtk_render_process_enabled: bool = Field(
        default_factory=lambda: sys.platform == "darwin",
        alias="VTK_RENDER_PROCESS_ENABLED",
    )
    vtk_shared_memory_max_bytes: int = Field(
        default=1024 * 1024 * 1024,
        alias="VTK_SHARED_MEMORY_MAX_BYTES",
    )
    three_d_transport: str = Field(default="webp", alias="DICOMVISION_3D_TRANSPORT")
    webrtc_video_codec: str = Field(default="vp8", alias="DICOMVISION_WEBRTC_VIDEO_CODEC")
    webrtc_video_bitrate_bps: int = Field(
        default=4_000_000,
        alias="DICOMVISION_WEBRTC_VIDEO_BITRATE_BPS",
    )
    webrtc_video_fps: int = Field(default=30, alias="DICOMVISION_WEBRTC_VIDEO_FPS")
    webrtc_initial_burst_frames: int = Field(
        default=2,
        alias="DICOMVISION_WEBRTC_INITIAL_BURST_FRAMES",
    )
    three_d_final_webp_method: str = Field(
        default="auto",
        alias="DICOMVISION_3D_FINAL_WEBP_METHOD",
    )
    expose_api_docs: bool | None = Field(default=None, alias="EXPOSE_API_DOCS")
    # Browser deployments can disable privileged sources independently of
    # file upload and the configured demo. Desktop and standalone clients use both.
    web_server_folders_enabled: bool = Field(default=True, alias="WEB_SERVER_FOLDERS_ENABLED")
    web_pacs_enabled: bool = Field(default=True, alias="WEB_PACS_ENABLED")
    web_sample_dicom_path: str | None = Field(default=None, alias="WEB_SAMPLE_DICOM_PATH")
    web_upload_dicom_root: str | None = Field(default=None, alias="WEB_UPLOAD_DICOM_ROOT")
    web_upload_max_files: int = Field(default=20_000, alias="WEB_UPLOAD_MAX_FILES")
    web_upload_max_bytes: int = Field(default=2 * 1024 * 1024 * 1024, alias="WEB_UPLOAD_MAX_BYTES")
    web_upload_max_archive_entries: int = Field(default=20_000, alias="WEB_UPLOAD_MAX_ARCHIVE_ENTRIES")
    web_upload_max_archive_uncompressed_bytes: int = Field(
        default=4 * 1024 * 1024 * 1024,
        alias="WEB_UPLOAD_MAX_ARCHIVE_UNCOMPRESSED_BYTES",
    )
    web_upload_max_archive_compression_ratio: int = Field(
        default=200,
        alias="WEB_UPLOAD_MAX_ARCHIVE_COMPRESSION_RATIO",
    )
    web_workspace_idle_seconds: int = Field(default=30 * 60, ge=0, alias="WEB_WORKSPACE_IDLE_SECONDS")
    web_upload_max_age_seconds: int = Field(default=30 * 60, alias="WEB_UPLOAD_MAX_AGE_SECONDS")
    web_upload_cleanup_interval_seconds: int = Field(
        default=30 * 60,
        alias="WEB_UPLOAD_CLEANUP_INTERVAL_SECONDS",
    )
    pacs_wado_cache_root: str | None = Field(default=None, alias="PACS_WADO_CACHE_ROOT")
    pacs_wado_cache_max_age_seconds: int = Field(default=24 * 60 * 60, alias="PACS_WADO_CACHE_MAX_AGE_SECONDS")
    pacs_wado_cache_cleanup_interval_seconds: int = Field(
        default=60 * 60,
        alias="PACS_WADO_CACHE_CLEANUP_INTERVAL_SECONDS",
    )

    def model_post_init(self, __context: object) -> None:
        # Use the resolved environment, including .env. Append to this instance's
        # default so the desktop launcher can still distinguish explicit policies.
        if "cors_origins" not in self.model_fields_set:
            self.cors_origins.append("same-origin" if self.is_production else "*")

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() in {"prod", "production"}

    @property
    def api_docs_enabled(self) -> bool:
        if self.expose_api_docs is not None:
            return self.expose_api_docs
        return self.app_env.lower() not in {"prod", "production"}

    @property
    def normalized_three_d_transport(self) -> str:
        return "webrtc" if self.three_d_transport.strip().lower() == "webrtc" else "webp"

    @property
    def normalized_webrtc_video_codec(self) -> str:
        return "h264" if self.webrtc_video_codec.strip().lower() == "h264" else "vp8"

    @property
    def normalized_webrtc_video_bitrate_bps(self) -> int:
        return max(500_000, min(int(self.webrtc_video_bitrate_bps), 20_000_000))

    @property
    def normalized_webrtc_video_fps(self) -> int:
        return max(15, min(int(self.webrtc_video_fps), 60))

    @property
    def normalized_webrtc_initial_burst_frames(self) -> int:
        return max(1, min(int(self.webrtc_initial_burst_frames), 3))

    @property
    def normalized_three_d_final_webp_method(self) -> str | int:
        value = self.three_d_final_webp_method.strip().lower()
        if value == "auto":
            return "auto"
        try:
            return max(0, min(int(value), 6))
        except ValueError:
            return "auto"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
