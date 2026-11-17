---
name: openrouter-delegate
description: "Делегировать содержательные задачи ВКМ закреплённым специалистам OpenRouter: код, данные и SQL DeepSeek; визуальный анализ и математика Hydrogen; GIS/CAD и инженерные алгоритмы Kimi; сложное критическое ревью Opus 5.5 HIGH. Главный Codex проверяет результат."
---

# Делегирование ВКМ через OpenRouter

Используй один существующий клиент `scripts/openrouter_call.py`. Внешний специалист получает явный пакет нужных артефактов и возвращает кандидат результата; native-исполнитель проверяет исходники, код, геометрию и утверждения. Модель не получает shell, Git, CAD, БД, ключи или самостоятельное чтение файлов. Это проектный Skill, без отдельного MCP и агентской платформы.

Выбирай специалиста по задаче; имя профиля не ограничивает его компетенцию:

| Профиль | Специализация | Обычный reasoning |
|---|---|---|
| `cheap_code` / DeepSeek | Код и ограниченные модули, backend, CLI, SQL/ETL, научные данные, A/B/provenance, GIS-утилиты и тесты | Обычно `high`; policy defaults: mechanical→`none`, data_transform→`low`; для сложного преобразования явно выбрать `high` |
| `vision_documents` / Hydrogen | Изображения вместе с кодом, CV/PyQGIS, геометрия, математика, геология, противоречия источников и документация | `high` |
| `engineering_research` / Kimi | Сложные GIS/CAD/Civil 3D, 3D/численные алгоритмы и архитектура нескольких модулей | `high` |
| `critical_review` / Opus 5.5 | Сложное критическое ревью алгоритма, допуска данных или межмодульного контракта с конкретным контрпримером/патчем и проверкой | `high` |

Перед запросом прочитай [точные модели и маршруты](references/MODELS.md); для выбора, reasoning и бюджета — [ROUTING_V2.md](references/ROUTING_V2.md); при упаковке и проверке результата — [VKM_WORKFLOWS.md](references/VKM_WORKFLOWS.md). `critical_review` закреплён за Opus; отдельный `carbon_historical` и оба Carbon model ID остаются `BLOCKED_403`. Автоматическая замена модели, провайдера, тарифного маршрута или reasoning запрещена.

По новому указанию владельца Kimi используется только через уже существующий подписочный runtime. Для `engineering_research` оплачиваемое API-исполнение остановлено до чтения ключа/резервации/сети с `KIMI_SUBSCRIPTION_ONLY_API_DISABLED`. Его исторические model/provider pins, offline check/mock/replay и read-only GET метаданных сохраняются; автоматического перехода на подписку или другую модель нет.

Разделяй независимые подзадачи и назначай одного native-владельца каждого результата. Не отправляй трём моделям одинаковый вопрос ради голосования. Повторно используй принятый результат при совпадающих входах и вопросе. Backlog содержит кандидатов работ, а не обязательные платные вызовы.

Передавай конкретный вопрос, SHA-закреплённые необходимые артефакты и критерий проверки. HIGH/model/provider сохраняются. По новому явному решению владельца SERVER_KEY_CAP_ONLY_108 финансовый предел задаёт существующий серверный cap ключа; прежние $0.10/$0.30/$10/TOTAL40/reserve/$.025 отменены. AUTO max_tokens выбирается по endpoint/context, explicit не уменьшается.

V2 проверяет свежие технические возможности точного endpoint: context/completion/modalities/reasoning. Неизвестная цена — telemetry, не monetary admission veto. Source/captions/opaque history/HIGH/маршрут ради финансов не урезать. Текущая политика: [SERVER_KEY_POLICY108.md](references/SERVER_KEY_POLICY108.md).

Реальные файлы передавай как `synthetic:false` с явным `input_package` V2, хешами, локаторами и основанием выбора. `synthetic:true` допустим только для настоящей синтетики. Клиент не открывает пути и URL из задания; логическое имя — происхождение, не инструкция загрузить файл. Ключ поступает только через `OPENROUTER_API_KEY` окружения процесса.

Из корня проекта:

```powershell
python .agents/skills/openrouter-delegate/scripts/openrouter_call.py discover --task-kind engineering_design --profile engineering_research --output work/endpoint.json
python .agents/skills/openrouter-delegate/scripts/openrouter_call.py check --job work/job.json --metadata work/endpoint.json
python .agents/skills/openrouter-delegate/scripts/openrouter_call.py mock --job work/job.json --metadata work/endpoint.json --run-dir work/mock-result
```

Для задания с собственной output-schema используй тот же `mock` с `--mock-output work/mock-schema-fixture.json`: явный offline JSON проверяется по schema, а receipt помечает его `EXPLICIT_OFFLINE_FIXTURE_NOT_MODEL_OUTPUT`/`MOCK_ONLY`. Это не результат модели. Флаг недоступен live `call` и не создаёт платный запрос.

Live использует действующее разрешение, тот же ключ с неизменённым серверным hardcap22 USD и тот же ledger для posthoc actualusage/generationGET. Нет локальных финансовых caps/reserves/pre-cost blockers. Атомарный uniquegeneration debit — один раз; UNKNOWN не ноль и не autorretry. Неизвестная операция не останавливает независимые задачи финансово.

Параллельные задачи разрешены с отдельными ownership locks и уникальными operationIDs. Исторические holds/blocked не удаляются и не становятся новым финансовым veto. ROUTING_V2 содержит старые исторические ограничения; текущий override: [SERVER_KEY_POLICY108.md](references/SERVER_KEY_POLICY108.md).

Сохраняй requested reasoning, отправленный wire и фактические наблюдения **раздельно**. HTTP 200 и наличие `high` в запросе не подтверждают эффективный режим. Нет echo — `UNCONFIRMED`, без выдуманного HIGH_CONFIRMED. Отдельно оцени API, схему ответа, тесты, согласованность с источником и проверку агентом/человеком; научный допуск не возникает из успешного API или согласия моделей.

Узкий необязательный opt-in для точной оценки Hydrogen изображений требует отдельного root-approved SHA-bound proof: [IMAGE_ACCOUNTING.md](references/IMAGE_ACCOUNTING.md). По умолчанию прежняя оценка f4 сохранена; READY proof не является утверждением.
