# Оценка модели

Все модели оценены на одном хронологическом test.

```text
         model  accuracy  macro_f1  duration_bars  false_switches  delay_bars
      majority    0.5421    0.2344      1873.1747          0.0000         NaN
          rule    0.4160    0.3487         4.4192         62.9612      2.4904
      catboost    0.4703    0.4372         2.7106        165.9107      0.6425
catboost_no_rd    0.4608    0.4151         4.1371         84.8416      0.2338
```

Полные метрики находятся в evaluation.json.
