---
name: vkm-opencode-worker
description: "Запускать из Codex ограниченные инструментальные задачи ВКМ через native Windows OpenCode и OpenRouter: расследование кода, structural fixes, source research и независимое review. Codex настраивает и принимает; пользователь только авторизуется."
---

# VKM OpenCode Worker

Главный исполнитель — Codex App. Этот skill делегирует bounded multi-step работу модели внутри OpenCode, а не просто пересылает запрос API. Для одиночного анализа без инструментов переиспользуй действующий `openrouter-delegate`; не запускай runtime без необходимости.

## Перед первым использованием

Прочитай `references/OPERATIONS.md`; при незавершённой установке выполни полный `CODEX_TASK_RU.md` из корня интегрированного runtime. Обнаружь его фактическое расположение через проектный `VKM_OPENCODE_BUNDLE_ROOT`/документированную конфигурацию; не предполагай sibling-layout. Установку, host manifest и MCP выполняешь ты. Пользователю передаётся только окно авторизации.

Не запускать Ori/Hermes/DeepSeek Harness/Claude Code, не переносить OpenCode в WSL и не трогать подписку основного Codex. Не обходить native qualification, HTTP/tool guards или ownership locks.

## Выбрать задачу и контекст

Назови недостающий результат и критерии. Установи base commit, точную область файлов, необходимый сценарий и один профиль OpenRouter. Проверь уже принятые результаты и актуальный источник проблемы. Не передавай весь репозиторий или научный корпус в prompt: дай вопрос, нужные locators и tools. Для неопределённого scope сначала отдельный review, затем edit по найденному точному списку.

Сценарии: `code_investigation`, `structural_change`, `source_research`, `independent_review`. Активные API-профили: DeepSeek для кода/тестов, Hydrogen для адресного визуального анализа, Opus для независимого ревью. Kimi через API запрещён текущим решением владельца; его подписочный маршрут проверяется отдельно. Выбор API-профиля определяется проверенными capabilities и задачей; профиль не считается доказательством качества. Подключай только нужные MCP-tools из сохранённого tools/list. В `required_tools` укажи конкретные действия, без которых задача не считается инструментально выполненной.

## Новый управляемый Harness

Если в `$CODEX_HOME/harness-tools.json` (либо `~/.codex/harness-tools.json`)
есть проверенная конфигурация VKM Harness, используй её постоянный controller
и выбранный Tool Profile: [HARNESS17.md](references/HARNESS17.md).
Перед вызовом проверь реальный package/source hash и текущий контракт запуска.
Это интеграция с тем же OpenRouter accounting, а не отдельный бюджет.
Один model run должен реально вызвать нужные tools и пройти независимые проверки.
Исторический standalone launcher ниже сохранён для явного совместимого режима;
не переключайся на него автоматически при отказе новой квалификации.

## Запуск

Runtime — `tools/vkm_opencode_worker/` от корня PUBLIC. Собери `vkm.opencode.job/2` с точными `read_paths` и `edit_paths`. Сам выполни `plan`, проверь config/model/provider/permissions/skill/base SHA; затем `run` через `tools/vkm_opencode_worker/tools/Invoke-VkmWorker.ps1`. Нет готового valid host — сначала наладь установку, не проси пользователя заполнить template. Secret только через существующий разрешённый env/credential store.

Один worker использует один отдельно закреплённый worktree; один writer на checkout сохраняется. Технические steps/time/context/output bounds, native/accounting qualification и model/provider/HIGH/tool/secret guards действуют. Финансовая власть SERVER_KEY_CAP_ONLY_108 — серверный cap существующего ключа; local TOTAL40/per-profile/per-session/reserves отменены. Actual bills учитываются posthoc атомарно/однократно. Независимые задачи параллельны; неизвестная операция не повторяется автоматически.

## Завершение

Прочитай receipt/handoff/events metadata и фактические файлы, самостоятельно запусти адресные тесты. Required tools должны быть реально вызваны; заявленный тест модели без независимого исполнения — не PASS. Любое scope violation требует расследования, не переносить весь diff автоматически.

Сверь actualusage/официальный generationGET. UNKNOWN не ноль; PosthocSession.reconcile_pending применяет подтверждённые счета однократно, затем закрывай pending конкретной задачи. Старые global pending/financial holds не блокируют независимые новые задачи; ownership locks/запрет retry той же неизвестной операции остаются. Текущий override: [SERVER_KEY_POLICY108.md](references/SERVER_KEY_POLICY108.md).

В существующее хранилище перенеси только принятый краткий handoff со ссылками, версиями и статусом. Научные FACT/DERIVATION/INTERPOLATION/UNKNOWN не повышаются из ответа модели. Память агента не заменяет corpus/evidence. Отчёт должен разделять requested/observed, API/schema/tests/review/scientific acceptance.
