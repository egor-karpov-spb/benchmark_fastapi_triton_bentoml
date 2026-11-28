# Запуск проекта с нуля

Эта инструкция запускает код из GitHub на новом компьютере: подготавливает модель и изображения, собирает контейнеры и выполняет короткие проверочные измерения. Новые прогоны сохраняются отдельно от исторической основной серии.

## Что потребуется

- Git и Python 3.12 на хосте.
- Работающий Docker Desktop с Linux-контейнерами; на Windows используется WSL2.
- Доступ в интернет для скачивания Python-пакетов, образов, готовых весов и архива изображений EuroSAT.
- Достаточно ресурсов для квоты сервиса 4 CPU / 4 ГиБ и отдельного генератора 3 CPU / 1 ГиБ. В исходном стенде для WSL настроены 8 CPU и 8 ГиБ памяти.

Команды ниже рассчитаны на PowerShell. Выполняйте их по очереди. Установка WSL и Docker описана в [основном README](../README.md#подготовка-окружения).

## 1 Получить исходники

```powershell
git clone https://github.com/egor-karpov-spb/benchmark_fastapi_triton_bentoml.git
cd benchmark_fastapi_triton_bentoml
python -m venv .venv
```

Проверьте `python --version`: нужен Python 3.12. Все последующие команды выполняются из корня клонированного репозитория.

## 2 Подготовить модель и изображения

```powershell
.venv/Scripts/python.exe -m pip install -r requirements/preparation.txt
.venv/Scripts/python.exe scripts/prepare_model.py
.venv/Scripts/python.exe scripts/prepare_inputs.py
.venv/Scripts/python.exe scripts/verify_correctness.py
```

Скрипты скачивают закреплённые готовые веса ResNet-18 и архив EuroSAT, проверяют контрольные суммы, экспортируют ONNX-модель, подготавливают 64 изображения и сравнивают вычисления с эталоном. Собственного обучения нет.

Создаются `artifacts/model/resnet18.onnx`, метаданные модели и файлы в `artifacts/corpus/`, включая `inputs.npy`, `reference_logits.npy` и `correctness.json`. Эти данные не хранятся в Git: их создаёт данный шаг. На другом окружении побайтное совпадение экспортированной модели с историческим файлом не гарантируется.

## 3 Собрать окружения сервисов и генератора

Убедитесь, что Docker Desktop запущен и команда `docker version` показывает серверную часть.

```powershell
New-Item -ItemType Directory -Force results
docker compose --profile checks --profile measurement build fastapi bentoml smoke loadgen
docker compose pull triton
```

В проекте есть контейнеры для FastAPI, BentoML, Triton, проверок и генератора нагрузки. В `compose.yaml` закреплены образы, ограничения ресурсов, подключения модели и входных данных.

## 4 Проверить один рабочий HTTP путь

```powershell
docker compose up -d fastapi
docker compose --profile checks run --rm --no-deps smoke fastapi
docker compose stop fastapi
```

Проверка ждёт готовности приложения и сравнивает его ответы с эталоном. После неё остановите сервис, прежде чем запускать измерения. При ошибке изучите `docker compose logs fastapi`.

Порт сервиса по умолчанию не публикуется на Windows. Проверяющий клиент работает в общей сети контейнеров и обращается к `http://fastapi:8000`. Поэтому отсутствие страницы на `http://localhost:8000` не является признаком неработающего сервиса.

## 5 Выполнить короткий прогон

Чтобы использовать готовые функции анализа, установите их зависимости в то же окружение хоста:

```powershell
.venv/Scripts/python.exe -m pip install -r requirements/analysis.txt
```

Пример короткого измерения FastAPI при 4 запросах/с, с прогревом 30 секунд и окном 15 секунд:

```powershell
.venv/Scripts/python.exe -m scripts.run_probe fastapi_no_batch --rate 4 --duration 15 --warmup 30 --layout p4_t1 --client-cpus 3
```

Сценарий сам запускает сервис, создаёт нагрузку, собирает показатели, сохраняет результаты и останавливает свой сервис. Дождитесь завершения одного прогона перед следующим. Другие контейнеры эксперимента в это время должны быть остановлены.

Аналогичные команды для остальных вариантов:

```powershell
.venv/Scripts/python.exe -m scripts.run_probe triton_no_batch --rate 4 --duration 15 --warmup 30 --layout p2_t2 --client-cpus 3
.venv/Scripts/python.exe -m scripts.run_probe bentoml_no_batch --rate 4 --duration 15 --warmup 30 --layout p2_t2 --client-cpus 3
.venv/Scripts/python.exe -m scripts.run_probe triton_batch --rate 4 --duration 15 --warmup 30 --layout p2_t2 --batch-size 4 --batch-latency 5000 --client-cpus 3
.venv/Scripts/python.exe -m scripts.run_probe bentoml_batch --rate 4 --duration 15 --warmup 30 --layout p2_t2 --batch-size 8 --batch-latency 180 --client-cpus 3
```

У Triton параметр задержки задан в микросекундах, у BentoML — в миллисекундах; их смысл тоже различается. На низкой нагрузке включённое объединение не гарантирует фактического образования групп.

## 6 Где посмотреть результаты

При запуске выводится уникальный каталог `results/probe/<идентификатор>/`. В нём сохраняются:

- `summary.json` и `summary.csv` — метрики и результаты проверок;
- `requests.jsonl` — записи отдельных запросов;
- `resources_service.jsonl` и `resources_client.jsonl` — ресурсы сервиса и генератора;
- `service.log`, `client.log`, `runner_status.json` — журналы и состояние запуска;
- `manifest.json` — настройки и происхождение конкретного прогона.

Для краткой оценки посмотрите `validity.passed`, `slo.passed`, `request_latency.p95_ms`, `failure_fraction` и `completion_throughput_rps` в `summary.json`. Код возврата команды не заменяет проверку этих полей: корректно измеренная перегрузка может не выполнить SLO, а недействительное измерение требует изучить причины в сводке.

Это диагностические прогоны. Их нельзя выдавать за новую основную серию или автоматически добавлять к опубликованным графикам.

## Исторические результаты и полное воспроизведение

[Основной отчёт](../results/analysis/resnet18-cpu-json-v1/RESULTS.md), таблицы и графики уже находятся в репозитории. Их можно читать без Docker и повторных измерений.

Полная исходная серия из 90 прогонов была выполнена в зафиксированном окружении. `scripts.run_main_series` проверяет конкретные версии, файлы, образы и происхождение данных. Новая сборка на другом компьютере не обязана пройти эти проверки. Сценарий `run_probe` выше позволяет проверить работу нового стенда без изменения исторической спецификации.

Для пересчёта исторических графиков из отдельных запросов нужны сохранённые исходные журналы, которые не входят в Git. См. [состав архива](ARTIFACTS.md), [проверенное локальное воспроизведение](REPRODUCTION.md) и [подробное объяснение устройства проекта](PROJECT_GUIDE.ru.md). Новая загрузка исходных изображений восстанавливает входы, но не исторические времена ответов.
