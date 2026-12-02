# Roman Nepali API

Install Django in the environment that already has this project's model
dependencies:

```bash
python3 -m pip install -r api/requirements.txt
```

From the repository root, start the development server with the visual page
enabled:

```bash
DJANGO_DEBUG=1 python3 api/manage.py runserver
```

Open `http://127.0.0.1:8000/` to use the converter.

Run the API tests with:

```bash
python3 api/manage.py test roman_nepali_api
```

Send a JSON `POST` to `http://127.0.0.1:8000/api/translate/`:

```bash
curl -X POST http://127.0.0.1:8000/api/translate/ \
  -H 'Content-Type: application/json' \
  -d '{"text":"k xa khabar"}'
```

The response contains the translated text:

```json
{"translation":"के छ खबर"}
```

The `text` field may contain up to 100,000 characters. The predictor is loaded
once on the first valid request and reused. Set `DJANGO_SECRET_KEY` and
`DJANGO_ALLOWED_HOSTS` for a deployment; the default settings are for local
development.
