# AMHF Native Core

Опциональная библиотека для разреженных действий FP64 в существующем AMHF. Библиотека экспортирует стабильный интерфейс C. Python-адаптер в vkm_world.representations.world0.native_core загружает конкретный DLL или SO из явного пути. Установка основного пакета Python не требует нативной сборки.

## Старт

На Windows запустите команды из консоли разработчика MSVC x64 с доступными CMake, Ninja и CUDA Toolkit. CUDA-вариант компилирует проверочное ядро sm120 и использует библиотечные cuSPARSE SpMM и независимый пакет SpMV.

```powershell
cmake -S native/amhf_core -B work/amhf-native-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMHF_NATIVE_CUDA=ON
cmake --build work/amhf-native-win --parallel 4
```

Переносимая сборка только для CPU использует тот же интерфейс. CPU-реализация предназначена для квалификации интерфейса и небольших проверок.

```bash
cmake -S native/amhf_core -B work/amhf-native-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMHF_NATIVE_CUDA=OFF
cmake --build work/amhf-native-cpu --parallel 4
```

Для тестов задайте AMHF_NATIVE_CORE_LIBRARY равной абсолютному пути собранной библиотеки. На Windows AMHF_NATIVE_DLL_DIRECTORY задаёт каталог библиотек CUDA. Запустите python -m pytest -q tests/world/test_native_core.py. Только из процесса, владеющего принятой общей блокировкой GPU, задайте AMHF_NATIVE_GPU_TESTS=1 и выполните CUDA-тесты.

## Граница интерфейса

План получает канонический CSR с отсортированными уникальными индексами и явными FP64 коэффициентами. Текущий интерфейс использует знаковые индексы int32. План владеет копией матрицы и закрепляет ширину пакета, размещение данных и устройство. Отказ по ограничениям размера, типа, памяти или библиотеки возвращает код статуса. Python поднимает NativeCoreError с этим статусом и сообщением.

```python
from vkm_world.representations.world0.native_core import Backend, Layout, NativeCore

core = NativeCore(library_path, dll_directories=[cuda_directory])
with core.csr_plan(matrix, rhs.shape[1], backend=Backend.CUDA_SPMM, layout=Layout.COLUMN_MAJOR) as plan:
    result = plan.apply(rhs)
```

Отдельные методы upload, execute и download позволяют измерять загрузку, резидентное действие и выгрузку. План CUDA использует собственные дескрипторы, поток и буферы. Выход копируется на CPU после завершения операции. В интерфейсе участвуют массивы NumPy. Интеграция с автоматическим дифференцированием PyTorch и передача резидентных тензоров потребуют отдельного интерфейса с контрактом владения потоком.

План не выбирает маршрут расчёта автоматически. Действующие физические допуски и решения исходной системы остаются в существующем диспетчере AMHF. Для практического выбора сравнивайте подготовку, переносы и полное время в том же объёме, поскольку резидентный замер ядра исключает стоимость пересылки.
