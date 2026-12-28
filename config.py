import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _resolve_repo_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def _load_dotenv_if_present(env_path: str | Path = BASE_DIR / ".env") -> None:
    path = _resolve_repo_path(str(env_path))
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    app_name: str
    ai_provider: str
    openai_api_key: str
    openai_model: str
    ollama_model: str
    ollama_host: str
    max_history: int
    database_path: str
    debug: bool = False

    @classmethod
    def from_env(cls, env_path: str | Path = BASE_DIR / ".env") -> "Settings":
        _load_dotenv_if_present(env_path)
        try:
            max_history = max(1, int(os.getenv("MAX_HISTORY", "20")))
        except ValueError:
            max_history = 20

        debug_raw = os.getenv("NEXUS_DEBUG", "false").strip().lower()
        debug = debug_raw in ("1", "true", "yes", "on")

        db_raw = os.getenv("DATABASE_PATH", "data/memory.db").strip() or "data/memory.db"
        db_path = str(_resolve_repo_path(db_raw))

        return cls(
            app_name=os.getenv("APP_NAME", "Nexus").strip() or "Nexus",
            ai_provider=os.getenv("AI_PROVIDER", "local").strip().lower() or "local",
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_model=os.getenv("OPENAI_MODEL", "").strip(),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:8b").strip() or "qwen3:8b",
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434").strip(),
            max_history=max_history,
            database_path=db_path,
            debug=debug,
        )