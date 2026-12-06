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
python scripts/amhf_p11/qualify_coupled_hybrid.py --checkpoint $selectedCheckpoint --sha256 $checkpointSha256 --output $newCoupledOutput
python scripts/amhf_p11/train_native_teachers.py --help
python scripts/amhf_p11/run_hybrid_b23.py --help
python scripts/amhf_p11/physical_continue.py --help
python scripts/amhf_p11/physical_birth_b24.py --help
python scripts/amhf_p11/physical_after_b24.py --help
python scripts/amhf_p11/physical_compare_scenarios.py --help
python scripts/amhf_p11/physical_b25.py --help
python scripts/amhf_p11/physical_final.py --help
python scripts/amhf_p11/observe_trajectory.py --help
```

Для контрольного B23 runner связывает нативный оператор и знаковые порты P10, замороженный checkpoint и фактический локальный допуск P11. Он делает одинаковые по исходному состоянию прямую и гибридную попытки, сохраняет три подшага и полный холодный readback. Метка `EXACT_RESIDUAL_SOLVE` учитывается отдельно от принятых обучаемых направлений. Уменьшение остатка должно наблюдаться у начальной поправки на исходном операторе и превышать оценку округления. Сравнение выигрыша включает затраты на граф, решатель и проверку.

Нативные программы, checkpoint, квитанции, сравнимые метрики и полевые продукты находятся в закрытой расчётной поставке. Команда `qualify_maxwell_scenarios.py` независимо создаёт численные сценарии с разными временами релаксации, нагрузками и собственной предысторией на одном контракте полного и двух половинных шагов. Этот эталон использует искусственную опору на 4096 координатах. `qualify_coupled_hybrid.py` проверяет принятые обучаемые фазы, работу прямого резерва и воспроизводимое состояние памяти на других трёхмерных численных моделях. Натурные наблюдения для этих команд не требуются.

`physical_b25.py` вычисляет независимые уровни L2 и L4 из собственного PRE B25. `physical_final.py` проверяет поля переноса на том же времени, фиксирует событие после воспроизведения квалифицированной траектории L4 и продолжает наследственный расчёт до заданной эпохи или штатного HOLD. Полное восстановление принятого поколения из поставки проверяется через `ForecastRuntime.current()`; управляющие квитанции содержат хеши последнего принятого состояния и историю его родителей. Сборка операторов для повторного решения использует закреплённые локальные входы P09, P10 и исторической механики.
