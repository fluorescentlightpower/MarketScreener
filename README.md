# MarketScreener · direction-state 1m

Классификатор устойчивого направления на минутных барах. Вход — 64 закрытых бара одного инструмента, горизонт разметки — 10 баров. Результат не является готовой торговой стратегией.

| Код | Класс | Смысл |
|---|---|---|
| −1 | SELL_HOLD | Устойчивое снижение |
| 0 | NEUTRAL | Устойчивое направление не подтверждено |
| 1 | BUY_HOLD | Устойчивый рост |

При недостоверном окне сервис выдает NO_SIGNAL с причиной и пустыми полями прогноза. Уверенность равна максимуму трех вероятностей. Порогов, сглаживания и калибровки нет.

## Запуск

В корне репозитория выполните в PowerShell с Docker Compose v2 и Linux-контейнерами

```powershell
docker compose up --build
```

В другом терминале после запуска процессов

```powershell
Invoke-RestMethod http://127.0.0.1:5000/health
Invoke-RestMethod http://127.0.0.1:5000/ready
docker compose logs --tail 10 worker
docker compose run --rm --no-deps -v "./tests:/app/tests:ro" ml_service python -m tests.e2e
```

Последняя команда отправляет синтетические окна и читает очередь результатов. Используйте отдельный тестовый стек с пустой очередью. Остановка через `docker compose down` сохраняет именованные тома.

### Локально без Docker

Поддерживаются Python 3.12 и 3.13. Пакет обучения указывает 3.13.18, Docker использует ветку 3.13, локальная проверка выполнена на 3.12.14. Версии CatBoost 1.2.10, NumPy 2.4.6, pandas 2.2.3 и scikit-learn 1.6.1. Для сервиса достаточно requirements.txt. Для оценки и тестов установите requirements-dev.txt.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m app.app
```

При наличии готового окружения используйте его Python. Синхронный Flask работает без брокера. Для локальной очереди запустите RabbitMQ 4 с доступом к vhost /, задайте RABBITMQ_HOST, RABBITMQ_USER, RABBITMQ_PASSWORD в обоих процессах и во втором терминале выполните `python -m worker.worker`. Локальный Flask предназначен для разработки.

## API и примеры

Nginx принимает HTTP на 127.0.0.1:5000 и передает запрос uWSGI. Процессы Flask и worker загружают одну модель на процесс, вызывают общий код src/inference и используют общий SQLite. Лимит тела HTTP — 16 МБ.

| Метод и путь | Ответ |
|---|---|
| GET /health | 200, `{"status":"ok"}` |
| GET /ready | 200 после проверки артефактов при старте или 503 с полем error |
| POST /infer, /predict | 200 с direction-response-v1 и items в исходном порядке |
| POST /predict_batch | 202 с полями status=accepted и job_id после подтверждения RabbitMQ |

Неверные JSON и общие поля дают 400, недоступная модель или инфраструктура — 503, внутренняя ошибка — 500. Неверный отдельный элемент дает диагностический результат. Асинхронный ответ поступает в RESULT_QUEUE с message_id, равным job_id. Повторный прогноз не публикуется. HTTP-метода опроса очереди нет.

Полный запрос формирует [tests/support.py](tests/support.py). В каждом вызове используются актуальные метки UTC и синтетические числа. Следующие команды выполняются с активным Python из корня проекта. Для асинхронной части нужен worker и брокер.

Пример тела запроса (массивы features и timestamps для наглядности показаны частично):

```json
{
  "timeframe": "1m",
  "lookbackSteps": 64,
  "featureColumns": [
    "rd_value",
    "open",
    "high",
    "low",
    "close",
    "volume"
  ],
  "generatedAt": 1793145600000,
  "items": [
    {
      "symbol": "BTCUSDT",
      "state": "READY",
      "reason": "window_ready",
      "pointCount": 64,
      "windowStartTimestamp": 1793141760000,
      "windowEndTimestamp": 1793145540000,
      "timestamps": [
        1793141760000,
        1793141820000,
        1793141880000
      ],
      "features": [
        [0.12, 95000, 95100, 94900, 95050, 125.4],
        [0.15, 95050, 95200, 95000, 95150, 142.6],
        [0.18, 95150, 95300, 95100, 95200, 187.4]
      ]
    },
    {
      "symbol": "ETHUSDT",
      "state": "READY",
      "reason": "window_ready",
      "pointCount": 64,
      "windowStartTimestamp": 1793141760000,
      "windowEndTimestamp": 1793145540000,
      "timestamps": [
        1793141760000,
        1793141820000,
        1793141880000
      ],
      "features": [
        [0.21, 3200, 3210, 3190, 3205, 245.1],
        [0.24, 3205, 3220, 3200, 3215, 310.5],
        [0.26, 3215, 3230, 3210, 3225, 287.3]
      ]
    }
  ]
}
```

```powershell
$base = "http://127.0.0.1:5000"
$body = python -m tests.support
Invoke-RestMethod "$base/infer" -Method Post -ContentType application/json -Body $body | ConvertTo-Json -Depth 6
$batch = $body.Replace("SYNTH", "SYNTH-ASYNC")
Invoke-RestMethod "$base/predict_batch" -Method Post -ContentType application/json -Body $batch
```

Запрос содержит timeframe=1m, lookbackSteps=64, featureColumns в порядке rd_value, open, high, low, close, volume, generatedAt в миллисекундах и непустой массив items. Для каждого элемента нужны symbol, state, reason, pointCount, windowStartTimestamp, windowEndTimestamp, timestamps и features размером 64 × 6 от старых строк к новым.

Пример результата из исторического пакета, округленный для чтения

```json
{"schema_version":"direction-response-v1","items":[{
  "schema_version":"direction-result-v1","status":"OK","reason":"model_prediction",
  "symbol":"0G","timeframe":"1m","windowEndTimestamp":1793145540000,
  "generatedAt":1797675043558,"model_version":"direction-1m-catboost-v2",
  "state":0,"state_name":"NEUTRAL","confidence":0.3897664,
  "probabilities":{"SELL_HOLD":0.2948284,"NEUTRAL":0.3897664,"BUY_HOLD":0.3154052},
  "price":0.2005,"processing_id":"023f24aaad48fb97ea0beadf","duplicate":false
}]}
```

При WARMUP статус будет NO_SIGNAL, причина window_not_ready, поля state, state_name, confidence, probabilities и price равны null. Подробности и ограничения описаны в [отчете об интеграции](reports/integration.md).

## Структура и артефакты

- [Исходный ноутбук](notebooks/Хакатон_на_18_12_26.ipynb) с кодом.
- src/config.py задает константы. src/audit.py, dataset.py, labels.py и features/builder.py отвечают за данные, разметку и общие признаки. src/train.py, evaluate.py и metrics.py реализуют эксперименты.
- app/app.py и worker/worker.py используют src/inference, src/service и src/transport. Конфигурация прокси находится в docker/nginx.conf.
- [artifacts/direction_1m](artifacts/direction_1m) содержит обе CBM, manifests, схемы, отчеты и версии исходного окружения. Вложенный README и requirements описывают эксперимент Colab. Для запуска сервиса используются файлы в корне.
- Модели включены в Git. Для восстановления из предоставленного пакета необходимо распаковать marketscreener-direction-artifacts.zip в отдельный каталог под artifacts с файлами непосредственно в нем и указать пути к model.cbm и model-manifest.json.

## Воспроизведение

Для аудита и оценки исходной версии в новом терминале с активным окружением

```powershell
$env:DATA_ARCHIVE = "$HOME/Downloads/marketscreener-2026-10-v1.zip"
python -m src.audit
python -m src.evaluate
```

CSV внутри ZIP располагаются как .../YYYY-MM-DD/SYMBOL.csv. Колонки timestamp, symbol, rd_value, open, high, low, close, volume и signal_barrier. Последняя проверяется при аудите схемы и исключена из обучения. Результаты audit-run.json и evaluation-run.json сохраняются в MODEL_DIR отдельно от исходных отчетов. При расхождении SHA-256 ZIP оценка требует совпадения имен и SHA-256 всех CSV с manifest обучения.

Для нового обучения задается DATA_ARCHIVE как выше и выбирается новый каталог и версию в отдельной сессии без переопределений MODEL_PATH и MANIFEST_PATH

```powershell
$env:MODEL_DIR = "runs/direction-v3"
$env:MODEL_VERSION = "direction-1m-catboost-v3"
python -m src.train
python -m src.evaluate
```

Обучение выполняет аудит и сохраняет обе модели, схемы и manifests. В каждом инструменте остается первая запись на метку времени, исключаются нечисловые и бесконечные значения. Даты делятся хронологически в пропорции 60/20/20 с округлением границ вниз. Последние 10 минут перед каждой границей исключаются из предыдущей части. Валидная метка требует десяти последовательных будущих баров. Для направления абсолютная доходность должна строго превышать медиану абсолютных будущих доходностей train, а минимум 6 из 10 закрытий должны быть на соответствующей стороне от исходной цены. Иначе класс 0. Признаки используют только текущий и прошлые бары.

Лимиты train и validation составляют 200 000 и 100 000 строк, seed 42. CatBoost MultiClass с балансировкой классов, до 100 итераций, depth 6, learning rate 0.05, L2 3, ранняя остановка по validation после 30 итераций. Эксперимент без rd_change использует те же строки. На общем test сравниваются обе модели, majority и правило по return_10 и sma_gap_10. Файл оценки сохраняет все метрики и признак превосходства над обоими baseline по macro F1 даже при отрицательном результате. Test не используется для настройки.

[Исходный отчет](artifacts/direction_1m/evaluation.md) воспроизведен на 1 972 453 примерах. Macro F1 составил 0,4372 с RD, 0,4151 без RD, 0,3487 у правила и 0,2344 у majority. Accuracy majority выше, чем у основной модели (0,5421 против 0,4703). Проверен один месяц. Частые переключения и неподтвержденное происхождение онлайн-RD ограничивают применимость. Гарантий качества на других периодах или доходности нет.

## Конфигурация, обновление и откат

Compose читает .env по образцу [.env.example](.env.example). Для локальных процессов следует задавать переменные через окружение. Демонстрационные настройки брокера предназначены только для локального стенда.

| Переменные | Назначение |
|---|---|
| MODEL_DIR, DATA_ARCHIVE | Каталог артефактов Python и путь к ZIP для offline-команд |
| MODEL_PATH, MANIFEST_PATH, MODEL_VERSION | Файл модели, manifest с соседними схемами и ожидаемая версия |
| STATE_PATH | SQLite, в Compose следует оставлять внутри state/ на общем томе |
| STALE_SECONDS, HISTORICAL_REPLAY | Лимит от открытия последнего бара 180 секунд, 1 разрешает старые закрытые окна |
| RABBITMQ_HOST, RABBITMQ_USER, RABBITMQ_PASSWORD | Подключение на 5672, локально хост localhost, внутри Compose rabbitmq |
| INPUT_QUEUE, RESULT_QUEUE | По умолчанию direction.1m.requests и direction.1m.results |
| RETRIES, LOG_LEVEL | Две дополнительные попытки, уровень INFO |

При обновлении следует поместить проверенный комплект в отдельный подкаталог artifacts, использовать уникальную версию, остановить прием, дождаться обработки очереди, сохранить прежние значения трех MODEL_* для сервиса. В .env поменять MODEL_PATH, MANIFEST_PATH и MODEL_VERSION согласованно, выполнить `docker compose up -d --force-recreate ml_service worker nginx`, проверить /ready и контрольное окно. Для отката восстановить предыдущие три значения и повторить перезапуск. Тома следует сохранять. Файлы загружаются при старте, горячей замены нет.

## Тесты

```powershell
python -m pytest -q tests/test_unit.py
python -m pytest -q tests/test_integration.py
```

Первый набор работает без весов и RabbitMQ. Второй требует настоящую модель. Тест исторического примера пропускается без examples.json. Команда проверки очереди приведена в разделе запуска. Синтетические окна проверяют только программный маршрут.
