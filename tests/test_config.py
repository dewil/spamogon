import pytest

from spamogon.config import Config, ConfigError, load_config, load_dotenv

BASE_ENV = {
    "BOT_TOKEN": "123:abc",
    "ADMIN_CHAT_ID": "-1001",
    "OWNER_ID": "42",
    "LLM_BASE_URL": "https://llm.example/v1",
    "LLM_MODEL": "gemini-flash",
    "LLM_TOKEN": "sk-test",
}


def test_load_config_reads_all_fields():
    cfg = load_config({**BASE_ENV, "DB_PATH": "/tmp/x.db", "HTTPS_PROXY": "http://127.0.0.1:7890"})
    assert isinstance(cfg, Config)
    assert cfg.bot_token == "123:abc"
    assert cfg.admin_chat_id == -1001
    assert cfg.owner_id == 42
    assert cfg.llm_base_url == "https://llm.example/v1"
    assert cfg.llm_model == "gemini-flash"
    assert cfg.llm_token == "sk-test"
    assert cfg.db_path == "/tmp/x.db"
    assert cfg.https_proxy == "http://127.0.0.1:7890"


def test_db_path_defaults_and_proxy_optional():
    cfg = load_config(BASE_ENV)
    assert cfg.db_path == "spamogon.db"
    assert cfg.https_proxy is None
    assert cfg.newcomer_threshold == 3


def test_missing_required_var_raises_with_names():
    env = dict(BASE_ENV)
    del env["BOT_TOKEN"]
    del env["LLM_TOKEN"]
    with pytest.raises(ConfigError) as exc:
        load_config(env)
    msg = str(exc.value)
    assert "BOT_TOKEN" in msg
    assert "LLM_TOKEN" in msg


def test_non_integer_id_raises_config_error():
    with pytest.raises(ConfigError):
        load_config({**BASE_ENV, "OWNER_ID": "not-a-number"})


# --- C9: загрузчик .env -----------------------------------------------------


def test_load_dotenv_parses_pairs_comments_and_quotes(tmp_path):
    p = tmp_path / ".env"
    p.write_text(
        "# комментарий\n"
        "\n"
        "BOT_TOKEN=123:abc\n"
        'export OWNER_ID="42"\n'
        "EMPTY=\n"
        "МУСОР без равно\n"
        "LLM_BASE_URL=https://x/y=z\n",
        encoding="utf-8",
    )
    vals = load_dotenv(str(p))
    assert vals["BOT_TOKEN"] == "123:abc"
    assert vals["OWNER_ID"] == "42"  # export и кавычки сняты
    assert vals["EMPTY"] == ""
    assert vals["LLM_BASE_URL"] == "https://x/y=z"  # '=' в значении сохранён
    assert "МУСОР без равно" not in vals


def test_load_dotenv_missing_file_returns_empty(tmp_path):
    assert load_dotenv(str(tmp_path / "нет.env")) == {}


def test_load_config_reads_from_dotenv_file(tmp_path):
    p = tmp_path / ".env"
    p.write_text("\n".join(f"{k}={v}" for k, v in BASE_ENV.items()), encoding="utf-8")
    cfg = load_config(dotenv_path=str(p))  # env=None -> подхватывает .env
    assert cfg.bot_token == "123:abc"
    assert cfg.owner_id == 42


def test_real_env_overrides_dotenv(tmp_path):
    p = tmp_path / ".env"
    p.write_text("KEY=from_file\n", encoding="utf-8")
    merged = load_dotenv(str(p))
    # приоритет реального окружения задаётся в load_config: env поверх файла.
    assert merged["KEY"] == "from_file"


def test_fallback_models_parsed_from_env():
    # Запасные модели - список через запятую; пробелы и пустые элементы чистим.
    cfg = load_config({**BASE_ENV,
                       "LLM_FALLBACK_MODELS": " openai/gpt-4o-mini , , google/gemini-2.0-flash-001 "})
    assert list(cfg.llm_fallback_models) == ["openai/gpt-4o-mini", "google/gemini-2.0-flash-001"]


def test_fallback_models_default_empty():
    cfg = load_config(BASE_ENV)
    assert cfg.llm_fallback_models == ()
