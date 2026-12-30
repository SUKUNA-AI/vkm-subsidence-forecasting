# Установка и запуск

Загрузите [ZIP исходников vkr-2026.2](https://github.com/SUKUNA-AI/vkm-subsidence-forecasting/releases/download/vkr-2026.2/AMHF-vkr-2026.2.zip). Распакуйте его и перейдите в каталог с `README.md`, `requirements.txt` и папкой `amhf`. Команды выполняются здесь. Для готового [наглядного примера](demo/README.md) устанавливать Python не требуется.

## Windows x64, PowerShell

Проверенная среда — CPython 3.13 x64. Если `py` не найден, проверьте `python --version`. Для версии 3.13 вместо `py -3.13` можно использовать `python`.

```powershell
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install numpy==2.5.4
& $py -m amhf --help
```

Теперь доступны [расчёт по съёмкам и проверка](docs/survey.md) и [построение рисунков](docs/plots.md). Активация окружения не нужна. После открытия нового окна PowerShell повторите строку с `$py`. В примерах, которые начинаются с `python`, можно заменить его на `& $py`.

### Проверка без обучения

Чтобы проверить расчёт по трём съёмкам, сравнение с контролем и построение рисунков, к NumPy достаточно добавить pytest. Последняя команда проверяет чтение открытых геодезических данных.

```powershell
& $py -m pip install pytest==8.4.2
& $py -m pytest -q tests/test_cli.py tests/test_survey.py tests/test_plots.py tests/test_examples.py::test_survey_metrics
& $py data/verify_coachella_gps.py
```

В файле `tests/test_examples.py` выбрана только проверка показателей линии. Второй тест этого файла запускает обучение.

### Расчёт с нейросетью

Для `demo`, `fit` и `forecast` установите также зависимости для центрального процессора. Видеокарта не нужна. Для первого скачивания нужен доступ к PyPI, PyTorch и PyG.

```powershell
& $py -m pip --isolated install --index-url https://pypi.org/simple -r requirements.txt
& $py -m pip check
& $py -c "import torch; from torch_scatter import scatter; assert torch.version.cuda is None; assert scatter(torch.ones(3), torch.tensor([0, 0, 1])).tolist() == [2.0, 1.0]; print(torch.__version__)"
```

Ожидается PyTorch 2.12.0+cpu. При импорте зависимостей возможны предупреждения PyTorch об устаревании `torch.jit.script` и `torch.jit.script_method`. Наличие предупреждения не заменяет проверку кода завершения.

Для прогноза по готовым весам перейдите к [численной сверке](docs/reproduction.md). Команда `& $py -m pytest -q` запускает полный набор тестов, включая обучение на учебных данных. На проверенной сборке прошли 90 тестов.

## Linux x86-64

Предусмотрены ссылки на процессорные сборки для CPython 3.13 и glibc от 2.28. Полный запуск выпуска проверен на Windows. Для Linux используйте следующие команды.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m amhf --help
```

Для учебного расчёта с обучением выполните `.venv/bin/python -m amhf demo --out results/demo`.

## Если запуск остановился

| Сообщение или симптом | Что проверить |
|---|---|
| `No module named amhf` | Команда запускается из каталога, внутри которого лежит папка `amhf`. |
| Не найдено совместимое колесо PyTorch | Проверьте, что это CPython 3.13 x64 и 64-разрядная ОС. Не смешивайте сборки CUDA и CPU. |
| Неверные заголовки таблицы | Экспортируйте CSV в UTF‑8 с запятыми, числа с десятичной точкой. Сравните с [шаблоном](examples/line.csv). |
| Папка занята результатами | Задайте другое имя после `--out`. Не удаляйте предыдущие результаты ради повторного запуска. |
| Нет файла участка или весов | По трём съёмкам доступен `survey`. Для `forecast` нужны параметры механики, соответствующие им веса и ожидаемая контрольная сумма. |
| Весам не соответствует матрица или эпоха | Проверьте неизменность модели участка и даты учебных целей. Для другой геометрии подготовьте отдельный расчёт. |
| Нет карты | Проверьте, что заданы обе координаты в метрах и у разных реперов разные пары координат. |

[Три способа работы с кодом](README.md) · [Численная сверка](docs/reproduction.md)
