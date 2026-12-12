# Данные Дзена

Канухин Александр Евгеньевич

[Условие задания](https://docs.google.com/document/d/1_gL7obhUxAD09bunubvA9k6y0zs4KZ-N4aznk_OrVWw/edit?tab=t.0)

## Подготовка данных

Скачать [zen_dataset.tar.gz](https://www.dropbox.com/scl/fi/8rm667v3e6pfcyptjkdpb/zen_dataset.tar.gz?rlkey=5yt0i7ha7ma0shq2mez33hz1x&e=2&dl=1) в корень репозитория рядом с папкой `hw2`. Распаковывать архив или преобразовывать файлы вручную не нужно.

Ноутбук читает два CSV-файла прямо из архива, по одной строке за раз.

- `zen_dataset/user_ratings.gz` содержит идентификатор пользователя и словари оценок `trainRatings` и `testRatings`. Тестовые оценки используем только для итоговой проверки.
- `zen_dataset/item_meta.gz` содержит идентификатор, заголовок и текст публикации.

## Запуск

В корне репозитория выполнить команды для Python 3.13, пропустив первую, если окружение уже создано.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r hw2/requirements.txt
```

Открыть `hw2/experiments.ipynb` в редакторе с поддержкой Jupyter, выбрать ядро из `.venv` и выполнить ячейки по порядку из каталога `hw2`.
