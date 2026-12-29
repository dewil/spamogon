# CLAUDE.md

Агентский контекст проекта. Человеческое описание - в README (импортируется ниже), документация и SDD - в `/home/dwl/Work/spamogon/docs`, локальная ссылка `docs` ведет туда; спека - в docs/requirements/ (SDD: спека первична, код ей следует).

@README.md

## Ключевые факты для работы

- Разработка по SDD: перед реализацией фичи свериться с docs/requirements/technical-spec.md и user-stories.md; расхождение кода со спекой - сначала правка спеки, потом код.
- TDD обязателен (rules/tests-coverage.md): RED -> GREEN -> REFACTOR, коммиты атомарные по user story.
- Никаких живых токенов в разработке: Telegram API, CAS и LLM в тестах - только моки. Секреты - в .env (не коммитится), в репо - .env.example с плейсхолдерами.
- Бизнес-логика (лесенка детекции, роутинг топик<->чат) отделяется от aiogram-хендлеров, чтобы тестироваться без сети.
- Боевой деплой - выделенный Linux-хост (systemd, исходящие при необходимости через `HTTPS_PROXY`); из dev-окружения деплой не выполняется. Реквизиты хоста - вне репо.

## Правила

@.claude/rules/typography-ru.md
@.claude/rules/subagents-usage.md
@.claude/rules/docs-maintenance.md
@.claude/rules/compact-results.md
@.claude/rules/addressing.md
@.claude/rules/secrets-handling.md
@.claude/rules/karpathy-guidelines.md
@.claude/rules/tests-coverage.md
@.claude/rules/error-exposure.md
