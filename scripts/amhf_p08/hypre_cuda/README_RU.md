# Профиль BoomerAMG на Windows CUDA

Мост использует hypre 3.2.1, собранный в отдельный префикс с CUDA, без MPI и в вещественном FP64. Для RTX 5070 Ti сборка библиотеки использует архитектуру CUDA 120. Поддерживаемые параметры указаны в [руководстве hypre](https://hypre.readthedocs.io/en/stable/solvers-boomeramg.html) и [документации CUDA для Windows](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html).

В командной строке Visual Studio для x64 укажите существующие префиксы библиотеки и набора CUDA.

```powershell
cmake -S scripts/amhf_p08/hypre_cuda -B $BridgeBuild -G Ninja "-DCMAKE_PREFIX_PATH=$HyprePrefix" "-DCUDAToolkit_ROOT=$CudaRoot" '-DCMAKE_BUILD_TYPE=Release' '-DCMAKE_CXX_FLAGS=/Zc:preprocessor'
cmake --build $BridgeBuild
```

Для контрольного запуска укажите подготовленный реестр численных входов с ожидаемым SHA-256. Сначала используйте небольшой оператор с независимо известным решением, затем точные нативные операторы с принятыми математическими эталонами. [Формат реестра и допуски](../../amhf_p07/hypre_README_RU.md)

```powershell
python scripts/amhf_p07/hypre_benchmark.py --pack $Pack --pack-sha256 $PackSha --bridge "$BridgeBuild/amhf_hypre_cuda.exe" --output $Output --cuda --threads 1
```

Матрица, иерархия и векторы итераций находятся на устройстве. Мост отдельно измеряет начальную передачу и перенос каждого входного и выходного вектора вокруг резидентного решения. Используется скалярная конфигурация PMIS, extended+i и симметричный фиксированный V-цикл с l1-Jacobi. Для каждой итерации PCG внутреннее начальное значение обнуляется. Исходные матрица и допуски проверяются на CPU, запись CUDA содержит фактическое устройство и снимки объёма свободной памяти.
