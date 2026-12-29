# Базовая фиксация GDN v3

Дата: 2026-12-22
Статус: начальная запись

## Решение

GDN v3 закреплён как единственная активная архитектура проекта. NGRC и старые версии LAERC перенесены в `archive/legacy` и не должны участвовать в production-сборке.

## Зафиксированные свойства

- рекуррентное состояние фиксированного размера на inference
- Gated DeltaNet по слоям
- causal convolution перед DeltaNet
- SwiGLU-блоки после recurrent mixing
- tied embedding/LM head по умолчанию
- CPU inference с NEON и Q4/Q8 quantization
- отдельный CPU и CUDA training backend

## Текущий checkpoint

Для включённых в репозиторий файлов `chat_v3.bin`, `chat_v3_q8.bin` и `chat_v3_q4.bin` команда `ngrc info` показывает 39.10M параметров. Размеры составляют 149.23 MB, 42.49 MB и 25.93 MB соответственно. Recurrent state имеет размер 1.43 MB.

## Следующие измерения

Нужно добавить воспроизводимые тесты CPU/CUDA, проверку save/load, сравнение FP32/Q8/Q4, perplexity на отложенном наборе, RSS и p50/p95 latency.

## Архитектурное решение по активациям

В GDN v3 feed-forward часть уже является SwiGLU. В CPU и CUDA forward используется `SiLU(gate) * up`. SiLU также используется внутри causal convolution и DeltaNet output gates как отдельная функция активации. Замена этих мест на полный SwiGLU не является эквивалентной оптимизацией и потребует дополнительных проекций.

## Инженерные проверки 2026-12-22

- `make clean && make` — успешно.
- `tests/smoke.sh` — успешно. Проверены GDN1 save/load, GDN2 checkpoint, CPU resume с optimizer state и Q4 quantization.
- Локальный Q4 inference benchmark — 283.6 tok/s на текущем ARM окружении, 64 токена, 2 потока.
- Kaggle CUDA baseline отправлен как `artemfabik/gdn-v3-baseline`, 2,000 шагов для первичной проверки T4 backend.
