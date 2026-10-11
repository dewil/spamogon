"""Загрузка и валидация конфигурации из окружения (FR-013).

Все секреты и параметры - только из env/`.env`. Отсутствие обязательной
переменной - падение на старте с понятным сообщением, без вывода значений.
"""

from __future__ import annotations

import os
import math
import re
from dataclasses import dataclass

REQUIRED = ("BOT_TOKEN", "ADMIN_CHAT_ID", "OWNER_ID", "LLM_BASE_URL", "LLM_MODEL", "LLM_TOKEN")

DEFAULT_DB_PATH = "spamogon.db"
NEWCOMER_THRESHOLD = 3
DEFAULT_JEV_MODEL = "typesafe/jev-1.13"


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
    jev_enabled: bool = False
    jev_token: str = ""
    jev_model: str = DEFAULT_JEV_MODEL
    jev_timeout_s: float = 3.0
    jev_approved_chat_ids: tuple[int, ...] = ()


def _jev_approved_chat_ids(value: str) -> tuple[int, ...]:
    if value == "":
        return ()
    error = "JEV_APPROVED_CHAT_IDS должен содержать уникальные отрицательные signed 64-bit ID через запятую"
    if type(value) is not str:
        raise ConfigError(error)
    ids = []
    for segment in value.split(","):
        segment = segment.strip()
        if not re.fullmatch(r"-[1-9][0-9]*", segment) or len(segment) > 20:
            raise ConfigError(error)
        chat_id = int(segment)
        if chat_id < -(2**63) or chat_id in ids:
            raise ConfigError(error)
        ids.append(chat_id)
    return tuple(ids)


def validate_jev_settings(model: str, timeout_s: float) -> None:
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}", model):
        raise ConfigError("JEV_MODEL должен быть непустым идентификатором модели")
    if (type(timeout_s) not in (int, float) or not math.isfinite(timeout_s)
            or not 0 < timeout_s <= 3.0):
        raise ConfigError("JEV_TIMEOUT_S должен быть числом в диапазоне (0, 3]")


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
    flag = env.get("JEV_ENABLED", "false")
    if flag not in ("true", "false"):
        raise ConfigError("JEV_ENABLED должен быть true или false")
    jev_token = env.get("JEV_TOKEN", "")
    if flag == "true" and (not isinstance(jev_token, str) or not jev_token.strip()):
        raise ConfigError("не задан JEV_TOKEN")
    jev_model = env.get("JEV_MODEL", DEFAULT_JEV_MODEL)
    try:
        jev_timeout_s = float(env.get("JEV_TIMEOUT_S", "3.0"))
    except (ValueError, TypeError):
        raise ConfigError("JEV_TIMEOUT_S должен быть числом в диапазоне (0, 3]") from None
    validate_jev_settings(jev_model, jev_timeout_s)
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
        jev_enabled=flag == "true",
        jev_token=jev_token,
        jev_model=jev_model,
        jev_timeout_s=jev_timeout_s,
        jev_approved_chat_ids=_jev_approved_chat_ids(env.get("JEV_APPROVED_CHAT_IDS", "")),
    )
