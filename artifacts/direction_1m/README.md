# Direction-state на 1m

Решение базовой части 1 с моделью direction-1m-catboost-v2.

## Запуск в Colab

1. Загрузить ноутбук под именем notebook.ipynb.
2. Загрузить архив данных в /content/marketscreener-2026-10-v1.zip.
3. Выбрать Runtime, затем Run all.
4. Результаты появятся в artifacts/direction_1m.

## Команда воспроизведения

jupyter nbconvert --to notebook --execute notebook.ipynb --output notebook-run.ipynb

## Содержимое

В архиве находятся модели CatBoost, manifests, схемы, примеры ответов,
метрики, отчеты и зафиксированные версии библиотек.

Исходный архив данных в репозиторий не включен.
Основная модель использует RD. Проверка проведена на одном месяце.
Совместимость с реальным API MarketScreener не подтверждена.
