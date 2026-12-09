# AMHF HP — межцикловой coverage ledger

## Назначение

`scripts/amhf_p12/hp_coverage.py` хранит фактически завершённые предъявления HP DATA-R1 независимо от планирования. Создание `TRAINING_PLAN.json`, `WINDOW_AUDIT.json` или нового focused subset не меняет committed coverage и не выполняет optimizer updates.

Схема: `vkm.amhf.hp-coverage-ledger/1`. Политика: `hp-cross-cycle-coverage/1`. Ledger привязан к bank SHA-256, sampler/focus revisions и семантическому `plan_identity`, который включает порядок recipe IDs, но не host-local пути.

## Planned и actual

- `planned` — состав закреплённого плана: recipes, parents, operators, origins, stages, rare focus tags и повторы.
- `committed` — только presentations из подтверждённых trainer-ом завершённых updates.
- `progress.update_offset` — локальный offset внутри текущего плана.
- `progress.cursor` — глобальный hierarchical sampler cursor, включая `coverage.offset` продолженного окна.
- `commits` — по одному receipt на commit, а не журнал каждого vector/presentation.

Для каждой категории сохраняются presentations и число уникальных рецептов. `effective_parent_count = N^2 / sum(n_parent^2)`. `repeats = presentations - unique_recipe_count`. Rare tags берутся только из явной классификации focused metadata; отсутствие tag без классификации не означает отрицательный результат.

## Граница commit для trainer

Trainer остаётся владельцем основного цикла. После фактического завершения непрерывного диапазона updates он вызывает:

```python
from scripts.amhf_p12.hp_coverage import commit_completed_atomic

ledger, receipt = commit_completed_atomic(
    ledger_path, plan,
    update_start=0,
    update_end=completed_updates,
    commit_id=stable_window_commit_id,
)
```

`commit_completed` — чистый вариант без файла. `commit_actual` дополнительно принимает фактические `actual_updates` и требует точного совпадения порядка и metadata с планом. Нельзя засчитать пропущенные, переупорядоченные или иностранные recipes.

Commit начинается только с текущего незакрытого offset. Один `commit_id` с тем же payload возвращает `IDEMPOTENT_RETRY` без двойного учёта; тот же ID с другим payload отклоняется. Изменение bank, policy, plan identity или metadata отклоняется.

Файл сериализуется через lock, повторно читается внутри lock и атомарно заменяется после flush/fsync. При ошибке записи прежняя полная версия сохраняется. После прерывания trainer повторяет незакоммиченный диапазон с тем же stable commit ID.

## Следующий focused цикл

`hp_training_window.build_window(..., coverage_ledger=path, coverage_ledger_sha256=sha)` получает read-only committed view. `hp_focus.select_focus` сначала предпочитает непредъявленные recipes и parents, затем использует общий пул по политике `FILL_FROM_UNSEEN_BASE_THEN_REPORT_SHORTFALL`.

По умолчанию committed recipe не выбирается повторно, пока доступны непредъявленные qualified recipes. Per-plan `parent_cap` сохраняется. Отдельный cross-cycle parent presentation cap может быть задан явно; исчерпание редкой страты приводит к deficit/base fill, а не к бесконечному дублированию parent.

`hp_coverage.new_ledger(new_plan, previous=old_ledger)` переносит только committed coverage и receipts, связывает новый plan и начинает его локальный progress. Старый файл остаётся неизменным.

## Единая подготовка

```bash
python -m scripts.amhf_p12.hp_prepare_data BANK.json selected.pt OUTPUT \
  --bank-sha256 BANK_SHA --focus-recipes 4096 --parent-cap 2 \
  --batch-size 2 --window-updates 512 --with-goal --goal-per-lane 16
```

Для следующего цикла добавляются `--coverage-ledger OLD_LEDGER --coverage-ledger-sha256 OLD_SHA`. Пакет содержит:

- `PROGRAM.json`;
- `GOAL_INDEX.json` при `--with-goal`;
- `TRAINING_PLAN.json`;
- `WINDOW_AUDIT.json` с окнами 64/256/512 updates;
- `COVERAGE_LEDGER.json` с нулевым либо перенесённым committed state;
- `PREPARED.json` как последний маркер завершения.

Файлы публикуются атомарно. При отсутствии `PREPARED.json` повторная команда проверяет `PROGRAM.json`, SHA входов и уже созданные артефакты, затем продолжает без повторного построения корректного индекса/плана. Изменённая конфигурация отклоняется, а не перезаписывается.

`PLAN_READY_NOT_TRAINING_READY` не является разрешением на обучение. Difficulty-aware sampling без фактических qualified measurements не включается. HARD остаётся происхождением model stage, goal sensitivity — не ошибкой модели. B08/B20/B23 не используются для selection/tuning.

## Проверки

`tests/world/test_p12_hp_coverage.py` проверяет exact resume, global cursor продолженного окна, idempotent retry, atomic interruption, foreign/missing metadata, protected carriers, parent concentration, no-repeat full coverage и bounded representation. Остальные HP tests проверяют перенос committed view в следующий focused cycle и resume preparation bundle.
