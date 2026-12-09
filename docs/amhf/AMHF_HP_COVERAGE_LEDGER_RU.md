# AMHF HP — межцикловой coverage ledger

## Назначение

`scripts/amhf_p12/hp_coverage.py` хранит фактически завершённые предъявления HP DATA-R1 независимо от планирования. Создание `TRAINING_PLAN.json`, `WINDOW_AUDIT.json` или нового focused subset не меняет committed coverage и не выполняет optimizer updates.

Схема: `vkm.amhf.hp-coverage-ledger/1`. Политика: `hp-cross-cycle-coverage/1`. Ledger привязан к bank SHA-256, sampler/focus revisions и семантическому `plan_identity`, который закрепляет весь состав, порядок, счётчики и курсоры плана. Host-local пути к закреплённым по SHA файлам исключаются из семантического хеша. Поле identity_revision=2 отличает новую привязку.

## Planned и actual

- `planned` — состав закреплённого плана: recipes, parents, operators, origins, stages, rare focus tags и повторы.
- `committed` — только presentations из подтверждённых trainer-ом завершённых updates.
- `progress.update_offset` — локальный offset внутри текущего плана.
- `progress.cursor` — глобальный hierarchical sampler cursor, включая `coverage.offset` продолженного окна.
- `commits` — по одному receipt на commit, а не журнал каждого vector/presentation.

Для каждой категории сохраняются presentations и число уникальных рецептов. `effective_parent_count = N^2 / sum(n_parent^2)`. `repeats = presentations - unique_recipe_count`. Rare tags берутся только из явной классификации focused metadata; отсутствие tag без классификации не означает отрицательный результат.

## Граница commit для trainer

Trainer собирает фактически выполненные микропакеты непрерывного диапазона. Состав микропакета включает loader group, индексы и исходную запись каждого рецепта. Типы индексов, тип метки стадии и весь физический контекст сверяются с той же позицией закреплённого плана.

1. После успешного optimizer/scheduler boundary сформировать hp_coverage_boundary вызовом actual_boundary(plan, update_start=..., actual_updates=..., commit_id=...).
2. Записать в тот же контрольный снимок last.pt поля hp_coverage_boundary и hp_coverage_actual_updates. Второе хранит ограниченный диапазон фактически предъявленных микропакетов. Снимок сохраняет также штатные optimizer, scheduler, RNG, run_config, cursor и hp_plan_cursor.
3. После атомарной публикации last.pt вычислить SHA-256 его байтов. В отдельный файл runtime-coverage.json спроецировать диапазон через commit_completed_atomic. Helper прочитает и проверит закреплённые байты контрольного снимка и файла плана.

```python
from scripts.amhf_p12.hp_coverage import commit_completed_atomic

ledger, receipt = commit_completed_atomic(
    runtime_ledger_path, plan, plan_path=training_plan_path,
    update_start=first_actual_update, update_end=last_actual_update_exclusive,
    actual_updates=actual_batches, commit_id=stable_window_commit_id,
    checkpoint_path=last_checkpoint_path, checkpoint_sha256=durable_checkpoint_sha256,
)
```

Сбой до записи last.pt оставляет прежнюю границу. Сбой после last.pt и до обновления журнала восстанавливается чтением этого checkpoint, извлечением его actual_batches и повторной проекцией с тем же commit ID. Сбой после записи обоих файлов возвращает IDEMPOTENT_RETRY при совпадении checkpoint SHA и полного payload. Чужой checkpoint, иной payload и зазор между offset отклоняются. Проекцию нужно завершить до публикации следующего last.pt, иначе последний checkpoint не содержит пропущенного диапазона.

Файл журнала перечитывается внутри блокировки и атомарно заменяется после flush/fsync. При ошибке записи прежняя версия сохраняется. commit_actual предназначен для симуляции из явно переданных батчей в памяти. save_atomic и загрузчик журнала отклоняют такую симуляцию как доказательство фактического покрытия.

### Пустые журналы прежней версии

Старое значение schema остаётся читаемым для журналов без предъявлений. Опубликованный COVERAGE_LEDGER.json не перезаписывается. rebind_empty_ledger(legacy, explicitly_pinned_plan) проверяет прежний идентификатор, полный сводный состав и стартовый курсор, затем возвращает новую привязку для отдельного файла. Прежние непустые журналы требуют отдельной реконструкции по фактическим checkpoint и автоматически не мигрируются.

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
