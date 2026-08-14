"""Загрузка и валидация конфигурации из окружения (FR-013).

Все секреты и параметры - только из env/`.env`. Отсутствие обязательной
переменной - падение на старте с понятным сообщением, без вывода значений.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

REQUIRED = ("BOT_TOKEN", "ADMIN_CHAT_ID", "OWNER_ID", "LLM_BASE_URL", "LLM_MODEL", "LLM_TOKEN")

DEFAULT_DB_PATH = "spamogon.db"
NEWCOMER_THRESHOLD = 3


class ConfigError(Exception):
    """Ошибка конфигурации: не задана или невалидна обязательная переменная."""


@dataclass(frozen=True)
class Config:
    bot_token: str
    admin_chat_id: int
    owner_id: int
    llm_base_url: str
    llm_model: str
    llm_token: str
    db_path: str = DEFAULT_DB_PATH
    https_proxy: str | None = None
    newcomer_threshold: int = NEWCOMER_THRESHOLD
    # Запасные модели на последние попытки: бесплатный пул отдает 429 при
    # своей загрузке (боевые отказы 08.2026), платная снимает уведомления.
    llm_fallback_models: tuple[str, ...] = ()


def _as_int(env: dict, key: str) -> int:
    try:
        return int(env[key])
    except (ValueError, TypeError):
        raise ConfigError(f"переменная {key} должна быть целым числом")


def load_dotenv(path: str) -> dict[str, str]:
    """Минимальный парсер `.env` (без зависимостей): KEY=VALUE построчно.

    Игнорирует пустые строки, комментарии (#) и строки без '='. Снимает
    префикс `export ` и одинарные/двойные кавычки вокруг значения. '=' внутри
    значения сохраняется. Отсутствие файла - не ошибка (возвращает {}).
    """
    values: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return values
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def load_config(env: dict | None = None, dotenv_path: str = ".env") -> Config:
    if env is None:
        # Реальное окружение приоритетнее .env (FR-013): файл заполняет только
        # то, что не задано в окружении (systemd передаёт через EnvironmentFile).
        env = {**load_dotenv(dotenv_path), **os.environ}
    missing = [k for k in REQUIRED if not env.get(k)]
    if missing:
        raise ConfigError("не заданы обязательные переменные: " + ", ".join(missing))
    return Config(
        bot_token=env["BOT_TOKEN"],
        admin_chat_id=_as_int(env, "ADMIN_CHAT_ID"),
        owner_id=_as_int(env, "OWNER_ID"),
        llm_base_url=env["LLM_BASE_URL"],
        llm_model=env["LLM_MODEL"],
        llm_fallback_models=tuple(
            m.strip() for m in (env.get("LLM_FALLBACK_MODELS") or "").split(",") if m.strip()
        ),
        llm_token=env["LLM_TOKEN"],
        db_path=env.get("DB_PATH") or DEFAULT_DB_PATH,
        https_proxy=env.get("HTTPS_PROXY") or None,
    )
