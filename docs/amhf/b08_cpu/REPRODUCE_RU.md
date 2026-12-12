# Воспроизведение и пределы проверки

Чтение архивов разрешено только в доверенном локальном контуре. Публичная часть включает код, синтетические тесты, аналитические главы, агрегаты и графики. Первичные векторы, идентификаторы строк, матрицы, частные квитанции, абсолютные пути и состояния оптимизатора остаются в отдельном каталоге результатов. Не загружать их в Git.

## Источники и автоматические проверки

| Объект | Идентификатор |
|---|---|
| R2B, база обоих PR | 857d52583d1aaa2f1060568d8015d2fbc7ec0fea |
| [PR №68](https://github.com/SUKUNA-AI/vkm-subsidence-forecasting/pull/68), исполнявшийся R2C | 4d977b56fd81d9485a98b98943a7e2e3e1293311 |
| [PR №69](https://github.com/SUKUNA-AI/vkm-subsidence-forecasting/pull/69), исследуемая исходная версия | f3cdd81b6c32ea95648465c02079c8c1b4d54ed8 |
| Подготовка R2C | 19c384dd6e92f13aab20d2207fa27c8782d66f1ba4217dffb35dfb3aff4183be |
| План R2C | a6714eae374591a4a997ef40d596dc001145564b49896387273ad45471fd69d5 |
| Расписание R2C | b2b399115f46a0d897e0e4878972ba83844f3470efb3a0928dcdf06f732c13fc |
| Ревизия linear-layernorm-fp64full | c972e5d27ab4c0ad33a3f3b398da1607288efd0fc5f2db3c85d1757728bfdbf3 |
| Историческая библиотека R2 | fa4ccba45e80626bf36142dbde6fc9216b7153538d650ed898d7cb041280734d |
| Матрица B08 | d0709d12a1b2b9ee25cb8b58b6be889410624129052e1e5f73ba373fa1edccb2 |
| Холодный старт | c96703c5a0c3c5a6d17c48f9ef83b8ab0080b6dee45839474e787e83d18d8d90 |
| HP 28160 | e66962c3c95ca0da797a57c1a2387c96adc81cd6cb3506f70c6fea278732ed3f |
| R2B 1024 | 79b5c35aefdd7029a54c84e62d25e61c03a76283330dc9cd79018861b1ab48cc |
| R2C 3386 | 166367d57c713b0f575bf22a404520bb632dd6edeba9276b411931cef8b29329 |

Снимок TRAIN, манифест разработки, монитор, архитектура и дополнительные состояния закреплены в [capture.py](../../../scripts/amhf_b08_cpu/capture.py). Хеши контрактов и логика восстановления представлены в [audit_plan_cpu.py](../../../scripts/amhf_b08_cpu/audit_plan_cpu.py). Исходный R2_REPORT_R2B_R2C_RU.md и решения владельца использованы как контекст. Сверены терминальные записи, контракты, файлы калибровки, повторного монитора и привязки точных векторов. Проверка их целостности не повторяет квалификацию.

| Запуск CI исходной ветки | Прошли | Упали тесты | Неожиданные пропуски | Номер артефакта |
|---|---:|---:|---:|---:|
| [№68 Linux](https://github.com/SUKUNA-AI/vkm-subsidence-forecasting/actions/runs/48960253946) | 3624 | 0 | 10 | 16610906121 |
| №68 Windows | 6584 | 0 | 7 | 16612060445 |
| [№69 Linux](https://github.com/SUKUNA-AI/vkm-subsidence-forecasting/actions/runs/48960256200) | 3645 | 0 | 11 | 16611465602 |
| №69 Windows | 6605 | 0 | 8 | 16612245439 |

Оба запуска имеют итог **FAIL** из-за учёта пропусков. По одной проверке CUDA и шести проверкам внешней библиотеки на каждой платформе, дополнительно три проверки закрепления файлов NTFS или ReFS на Linux. У №69 ещё пропуск степени −1070. Проверки корпуса и предварительных условий Windows прошли. Исходные ветки не изменялись. В исследовательской ветке зависимости обозначены существующими маркерами gpu и native_source. Только для трёх точных платформенных случаев на Linux учтена конкретная причина недоступности. Другие причины и пропуски этих же тестов на Windows запрещены. Платформенно независимые проверки обязательны. Все шесть проверок библиотеки выполнены отдельно с локальной сборкой CPU без CUDA и Torch. Выполнение GPU-теста здесь запрещено, он не считается пройденным.

## Команды

Запуск из корня исследовательской копии. ROOT — корень архивов R2, OUT — **новый** частный каталог, HP — каталог архивного длительного прогона HP, содержащий model. Переменная ML указывает на ранее установленный интерпретатор с зависимостями архитектуры. Команды приведены для PowerShell. Модули читают только разрешённые записи B08 и TRAIN. Исходные файлы доступны только для чтения. Во всех вызовах использовать скрытую оболочку и один вычислительный поток. Не запускать одновременно тяжёлые процессы. Для снимков нужен архив с первоначальными путями к данным и локальный доступ к его зависимостям. Никаких загрузок по сети эти программы не делают.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONPATH = "$PWD/src;$PWD"
$env:MPLCONFIGDIR = $OUT
$env:TEMP = $OUT
$env:TMP = $OUT
$S = 'scripts/amhf_b08_cpu'
python -B "$S/audit_plan_cpu.py" --root $ROOT --out "$OUT/plan" --source $PWD
& $ML -B "$S/audit_state_cpu.py" --root $ROOT --hp $HP --out "$OUT/state"
python -B "$S/dense_check.py" "$OUT/dense.csv"
python -B "$S/check_envelope.py" $PWD "$OUT/analytic"
& $ML -B "$S/capture.py" $ROOT $OUT b08 --hp-long "$HP/model"
& $ML -B "$S/capture.py" $ROOT $OUT monitor
& $ML -B "$S/gradient.py" $ROOT $OUT
& $ML -B "$S/activation.py" $ROOT $OUT
python -B "$S/gradient_tables.py" $OUT
foreach ($split in 'b08','monitor') {
    python -B "$S/geometry.py" $ROOT $OUT $split
    if ($LASTEXITCODE) { throw 'geometry' }
    python -B "$S/spectrum.py" $OUT $split
    if ($LASTEXITCODE) { throw 'spectrum' }
}
python -B "$S/cross.py" $OUT
python -B "$S/pcg.py" $OUT
python -B "$S/parity.py" $ROOT $OUT "$HP/model"
python -B "$S/summarize.py" $OUT "$OUT/export" "$OUT/state"
python -B "$S/verify_campaign.py" $ROOT $OUT "$OUT/state" "$OUT/plan"
```

Контролировать код возврата каждой команды и остановиться при несовпадении источника, нечисле, неполной паре или ином сбое. Частичные результаты нельзя смешивать между версиями. Для текущей кампании подкаталоги планирования и состояния называются plan/private03 и state/private_02. Исторический запуск монитора разделён по операторам на две части, порядок внутри оператора сохранён. Итоговый набор содержит 20 операторов монитора и один контрольный. Промежуточный набор из 18 операторов не использован как итоговый.

Окружение модели — Python 3.13.13, Torch 2.15.0+cu134 на CPU, NumPy 2.5.4. Для таблиц и независимых проверок — Python 3.13, NumPy 2.4.4, SciPy 1.17.1, PyTorch 2.12, mpmath 1.3, pandas и Matplotlib 3.10.9. Архивная библиотека CUDA не выполнялась. При импорте зависимостей возможен диагностический вывод Warp об отсутствии видимого устройства. Программы читают веса через weights_only=True с map_location=cpu. Режим train в gradient.py и activation.py воспроизводит режим прямого прохода C1 на TRAIN, без оптимизатора, обновлений или сохранения параметров. В контрольном расчёте используются eval и no_grad.

### Какие таблицы проверять

* comparison32.csv — 32 парные строки, индексы с нуля, все четыре основных снимка. b08_paired и monitor_paired включают контрольные суммы входов, решения NNLS, коэффициенты из пути обучения, оракулы, масштабы и метрики. Из 448 строк B08 каждая задача имеет 14 вариантов, в том числе две классические пары и повтор HP с другой точностью. На мониторе 720 строк для 120 задач. replay и replay_summary связывают только доступные архивные пары.
* Файлы directions содержат поправку к эталону и четыре выхода каждого варианта. Сохранены нормы в смещениях, энергии и силах, скалярные произведения, углы, защищённая доля и ошибки в двух нормировках. Файлы operators и bands содержат спектральные и локальные измерения. В cross виден порядок парной подстановки. pcg содержит все 4800 строк, включая шаг ноль. Сами массивы хранятся отдельно в NPZ.
* В gradient находятся 39 пар файлов с исходными производными и компонентами по микробатчам. gradient_tasks, gradient_groups, gradient_terms, gradient_cosines включают 78 строк задач, 12 групп, 672 записи по компонентам и 4704 записи матрицы. activation содержит подписанные счётчики SiLU, reference_norms — знаменатели. Пустое значение косинуса означает нулевую норму хотя бы одной производной. Результат с отсутствующей обязательной метрикой отклоняется.
* Состояние содержит таблицы всех шагов, групп, тензоров, операторов и выборов монитора. Таблицы плана включают последовательность, изменения соседства и назначения разделов TRAIN. Файл evidence.json закрепляет хеши входных квитанций и полученных таблиц. Воспроизведение оценивается по числам, идентичности входов и полноте пар. Время операций и бинарное представление разных версий библиотек не обязаны совпадать.

### Проверки кода

Подготовить локальную библиотеку в новом частном каталоге сборки и задать путь AMHF_CPU_GATHER_LIBRARY. Для платформы Windows x64 подходят следующие команды.

```powershell
cmake -S native/amhf_core -B "$OUT/nativecpu" -DAMHF_NATIVE_CUDA=OFF -DAMHF_NATIVE_TORCH=OFF
cmake --build "$OUT/nativecpu" --config Release
$env:AMHF_CPU_GATHER_LIBRARY = "$OUT/nativecpu/Release/amhf_native_core.dll"
python -B -m pytest -q -p no:cacheprovider --basetemp "$OUT/pytest" -m 'not gpu' tests/world/test_scale_robust_residual.py tests/world/test_amhf_b08_plan.py tests/world/test_amhf_b08_state.py tests/world/test_amhf_b08_envelope.py tests/world/test_amhf_b08_geometry.py tests/world/test_offline_checks.py tests/world/test_p12_hp_native_cpu.py tests/world/test_p12_hp_shard_verification.py tests/world/test_p12_deterministic_csr.py
python -B scripts/verify_canonical_repository.py --output "$OUT/canonical.json"
```

В двух локальных наборах прошли 301 и 24 проверки, одна проверка GPU не выбиралась. Независимый повтор dense_check дал те же семь строк чисел. В исходных PR эти результаты статуса CI не меняют. Общая математическая приёмка, перенос на CUDA и проверка полноразмерного обучающего пути в эту серию не входят.
