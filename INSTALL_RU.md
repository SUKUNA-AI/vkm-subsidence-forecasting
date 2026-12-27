# Установка и проверка AMHF R32F на CPU

Для Windows x86-64 используйте CPython 3.13 и PowerShell. Команды выполняются из каталога, в котором находятся `amhf/` и `requirements.txt`.

```powershell
py -3.13 -m venv .venv
$amhfPython = ".\.venv\Scripts\python.exe"
& $amhfPython -m pip --isolated install --index-url https://pypi.org/simple -r requirements.txt
& $amhfPython -m pip check
& $amhfPython -c "import torch; from torch_scatter import scatter; assert torch.version.cuda is None; assert scatter(torch.ones(3), torch.tensor([0, 0, 1])).tolist() == [2.0, 1.0]; print(torch.__version__)"
& $amhfPython -m amhf --out run-synthetic
& $amhfPython -m pytest -q
```

Для запуска нужен новый или пустой каталог `run-synthetic`. При повторном запуске укажите другой путь. Выходные файлы относятся к учебной синтетической конфигурации.

Файл зависимостей задаёт процессорные сборки PyTorch 2.12.0, TorchVision 0.27.0 и расширения `torch-scatter` 2.1.2 для этой версии PyTorch с контрольными суммами SHA-256. Остальные пакеты устанавливаются из PyPI. Их версии зафиксированы в `requirements.txt` и `requirements-constraints.txt` по окружению Windows. PhysicsNeMo 2.2.0 использует стандартный пакет Warp (136 МБ для Windows), который содержит компоненты CUDA и поддерживает выполнение на CPU. Для этого примера установка CUDA и видеокарта не требуются. [Документация PyTorch](https://docs.pytorch.org/get-started/) · [Документация PyG](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) · [Документация Warp](https://nvidia.github.io/warp/latest/user_guide/installation.html)

Для Linux x86-64 предусмотрены ссылки на процессорные колёса для CPython 3.13 и glibc 2.28 или новее. Используйте `python3.13 -m venv .venv` и `.venv/bin/python` вместо переменной PowerShell. Сквозная проверка приведённых команд выполняется на Windows.
