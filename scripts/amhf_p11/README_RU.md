# AMHF P11

Код использует принятый формат нативных состояний, `ForecastRuntime` и существующий физический механизм допуска. В режиме PSE v3 знаковая невязка поступает в локальные волокна и порты до передачи сообщений. Компонентный глобальный канал распространяет сигнал по существующей многомасштабной иерархии. Временные признаки берутся из текущих физических полей и точного `dt`. Наследственная память сохраняется нативным шагом.

## Команды

Установленный runtime PhysicsNeMo/PyTorch и `src` на `PYTHONPATH` используются и при обучении, и для исполнения checkpoint. Запуски с CUDA используют общую блокировку GPU проекта. Каталоги вывода команд задаются отдельно от принятых состояний.

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
python scripts/amhf_p11/qualify_maxwell_scenarios.py $newScenarioOutput
python scripts/amhf_p11/train_residual_pse.py register $newPlan --scale full
python scripts/amhf_p11/train_residual_pse.py train $newPlan $newTrainingOutput --device cuda --epochs 20
python scripts/amhf_p11/train_residual_pse.py assess $newPlan $newIndependentOutput --checkpoint $selectedCheckpoint --training-receipt $trainingReceipt
python scripts/amhf_p11/run_hybrid_b23.py --help
python scripts/amhf_p11/physical_continue.py --help
python scripts/amhf_p11/physical_birth_b24.py --help
python scripts/amhf_p11/physical_after_b24.py --help
python scripts/amhf_p11/observe_trajectory.py --help
```

Для контрольного B23 runner связывает нативный оператор и знаковые порты P10, замороженный checkpoint и фактический локальный допуск P11. Он делает одинаковые по исходному состоянию прямую и гибридную попытки, сохраняет три подшага и полный холодный readback. Метка `EXACT_RESIDUAL_SOLVE` учитывается отдельно от принятых обучаемых направлений. Уменьшение остатка должно наблюдаться у начальной поправки на исходном операторе и превышать оценку округления. Сравнение выигрыша включает затраты на граф, решатель и проверку.

Нативные программы, checkpoint, квитанции, сравнимые метрики и полевые продукты находятся в закрытой расчётной поставке. Команда `qualify_maxwell_scenarios.py` независимо создаёт численные сценарии с разными временами релаксации, нагрузками и собственной предысторией, на одном контракте полного и двух половинных шагов. Этот эталон использует искусственную опору на 4096 координатах.
