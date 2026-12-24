# RetailHero Uplift API

Сервис оценивает, как SMS меняет вероятность покупки для конкретного клиента. T-learner использует два классификатора логистической регрессии с `C=0.001` и признаки профиля и покупок. Прогноз `uplift` равен `p_sms - p_control` и сохраняется в PostgreSQL вместе с обеими вероятностями.

## Запуск в Docker

Запускайте команды из `checkpoint4`. Готовые веса находятся в `artifacts/retailhero.joblib`. Создайте `.env` на основе [.env.example](.env.example). Для `POSTGRES_PASSWORD`, `JWT_SECRET` и `API_PASSWORD` сгенерируйте три разных значения, каждый раз выполняя `python -c "import secrets; print(secrets.token_hex(32))"`. Логин по умолчанию — `admin`. Файл `.env` хранится локально и исключён из Git и контекста сборки.

```bash
docker compose up --build -d
docker compose ps
docker compose exec api id -u
```

Ожидаемый UID приложения — `10001`. Откройте [страницу сервиса](http://127.0.0.1:8000/) или [Swagger UI](http://127.0.0.1:8000/docs). Схема OpenAPI доступна на `/openapi.json`. При необходимости поменяйте `API_PORT` в `.env`.

При старте API выполняет `alembic upgrade head`. Эти команды запускают PostgreSQL и отдельно применяют миграции к пустой или существующей базе.

```bash
docker compose up -d --wait db
docker compose run --rm --build --no-deps api alembic upgrade head
```

После миграции история пуста. Первый запуск `POST /forward` из примера ниже создаёт начальную запись. Конфигурация единственного пользователя берётся из `.env`. История хранится в томе `postgres_data` и доступна после перезапуска.

## Веб-интерфейс

На `/` можно заполнить профиль вручную или нажать **Заполнить пример**, затем **Рассчитать прогноз**. Страница показывает вероятности покупки с SMS и без неё, разницу в процентных пунктах и историю с фильтром по модели и пагинацией. Для удаления прогноза войдите с `API_USERNAME` и `API_PASSWORD` из `.env`. При обновлении страницы нужно войти заново.

## Примеры API

```bash
curl -fsS http://127.0.0.1:8000/info
```

Тело ответа `200 OK` выглядит так.

```json
{
  "name": "RetailHero Uplift API",
  "description": "Estimates the change in purchase probability from sending an SMS.",
  "model": "retailhero-logit-rfm-v1",
  "reference_date": "2019-03-19T00:00:00"
}
```

Передайте данные профиля и агрегаты по уникальным чекам из [примера](examples/forward.json). Даты передаются без часового пояса в календаре исходного датасета. Покупки должны предшествовать 19 марта 2019 года. Если истории покупок нет, поле `purchases` можно опустить. Команда одинаково работает в Bash и PowerShell с `curl.exe` вместо `curl`.

```bash
curl -i http://127.0.0.1:8000/forward -H 'Content-Type: application/json' --data-binary '@examples/forward.json'
```

Пример ответа `201 Created` для модели, обученной на данных RetailHero. Идентификатор и время создания зависят от состояния базы.

```json
{
  "id": 1,
  "model": "retailhero-logit-rfm-v1",
  "p_sms": 0.5786395652,
  "p_control": 0.5530450909,
  "uplift": 0.0255944743,
  "created_at": "2026-12-24T11:31:44.487839Z"
}
```

Здесь прогнозируемый прирост составляет около 2,56 процентного пункта. Некорректные данные дают `422`.

`POST /forward` также принимает непустой JSON-массив профилей. Для массива ответ `201 Created` содержит список прогнозов в порядке входных данных. Сервис сохраняет все записи запроса одной транзакцией. Пустой массив или ошибка в любом профиле дают `422` без добавления записей в историю.

```bash
curl -i http://127.0.0.1:8000/forward -H 'Content-Type: application/json' --data-binary '[{"age":45,"gender":"U"},{"age":31,"gender":"F"}]'
```

Получите две последовательные страницы. При неизменных данных и наличии как минимум двух прогнозов в ответах будет по одной записи с разными ID. Фильтр `model` применяется до пагинации, записи сортируются по возрастанию ID. При отсутствии совпадений возвращается `[]`, при `limit <= 0`, `limit > 100` или `offset < 0` — `422`.

```bash
curl -fsS 'http://127.0.0.1:8000/history?model=retailhero-logit-rfm-v1&limit=1&offset=0'
curl -fsS 'http://127.0.0.1:8000/history?model=retailhero-logit-rfm-v1&limit=1&offset=1'
```

В `/docs` выполните `POST /token` с JSON-полями `username` и `password` из `.env`. Ответ `200 OK` содержит `access_token`, `token_type` и `expires_in` в секундах. Скопируйте `access_token` в поле **Authorize** или передайте его через заголовок `Authorization: Bearer <token>`.

```bash
curl -i -X DELETE http://127.0.0.1:8000/history/1
curl -i -X DELETE http://127.0.0.1:8000/history/1 -H "Authorization: Bearer $TOKEN"
```

В примере подставьте ID из ответа `POST /forward` и установите `TOKEN` равным `access_token`. Первый запрос вернёт `401` и оставит запись в истории. Второй вернёт `204 No Content` и удалит запись. Повторный запрос с действительным токеном даст `404`. После `docker compose restart` удалённая запись по-прежнему отсутствует в `GET /history`.

## Архитектура

Для `POST /forward` маршрут из `app/routes.py` принимает профиль `ForwardRequest` или список таких профилей `ForwardBatch` из `app/schemas.py`. FastAPI через `Depends` передаёт загруженную модель из `app/inference.py` и сессию из `app/db.py`. `app/service.py` вызывает модель, сохраняет результат через `SQLAlchemy ORM`, а FastAPI формирует ответ по `PredictionResponse`. На `DELETE /history/{prediction_id}` дополнительный `Depends` вызывает `require_user` из `app/auth.py`. Тот проверяет подпись, срок действия и идентификатор пользователя до вызова операции удаления.

## Тесты

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

Тесты на `TestClient` обучают небольшую модель на синтетических данных и применяют миграцию к временной SQLite. Они проверяют `/info`, прогноз и его сохранение, ответы `422` и `401`, две страницы отфильтрованных записей, удаление и повторное чтение после перезапуска приложения.

## Переобучение модели

Для переобучения положите `clients.csv`, `purchases.csv` и `uplift_train.csv` из [набора данных RetailHero](https://ods.ai/competitions/x5-retailhero-uplift-modeling/data) в `data/`. Обучение повторяет разбиение из ML-чекпойнта и использует выборку разработки. Команда сохраняет веса в `artifacts/retailhero.joblib`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-api.txt
python -m app.train
```

В PowerShell используйте `py -3.12 -m venv .venv`, затем `.venv\Scripts\python.exe -m pip install -r requirements-api.txt` и `.venv\Scripts\python.exe -m app.train`.
