# Лабораторная работа № 7
## Комплексная автоматизация MLOps: Pandera, Great Expectations, KS-тест и GitHub Actions

В проекте реализован учебный вариант на датасете Iris из `scikit-learn`, как разрешено методическими указаниями.

### Состав проекта

- `data_validation.py` — схема Pandera и проверки Great Expectations.
- `test_pipeline.py` — пять автоматических тестов Pytest, включая проверку отсутствия дрейфа и обнаружение искусственно созданного дрейфа.
- `requirements.txt` — зависимости Python.
- `.github/workflows/pytest_ci.yml` — автоматический запуск тестов при `push` и `pull_request`.
- `Dockerfile` — дополнительная контейнеризация с запуском тестов.

### Запуск в macOS / PyCharm

Рекомендуется Python 3.10 для соответствия настройке GitHub Actions.

1. Откройте папку проекта в PyCharm.
2. Создайте виртуальное окружение проекта.
3. В терминале PyCharm выполните:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -v
```

Успешный запуск должен завершиться пятью тестами со статусом `PASSED`. Для KS-теста используются две непересекающиеся выборки по 75 строк. В нормальном сценарии порог p-value > 0.01, при имитации дрейфа — p-value < 0.05, как в методичке.

### GitHub Actions

1. Создайте пустой репозиторий на GitHub.
2. Откройте терминал в корне проекта.
3. Выполните команды:

```bash
git init
git add .
git commit -m "Add MLOps validation and tests"
git branch -M main
git remote add origin https://github.com/ВАШ_ЛОГИН/ВАШ_РЕПОЗИТОРИЙ.git
git push -u origin main
```

4. Откройте репозиторий на GitHub и вкладку **Actions**.
5. Дождитесь завершения workflow со статусом `success`.

В команде `git remote add origin` замените адрес на URL своего репозитория.

### Дополнительно: Docker

Если Docker Desktop установлен и запущен:

```bash
docker build -t mlops-testing-app:v1 .
docker run --rm mlops-testing-app:v1
```

### Важно

Это базовая самостоятельная реализация по шаблону Iris из методички. Она не включает ваш существующий FastAPI/MLflow-проект и не содержит скриншотов или готового отчёта. Если преподаватель требует адаптацию именно к собственному датасету, признаки и проверки нужно будет заменить на соответствующие вашему набору данных.
