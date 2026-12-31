# Roman Nepali API

Part of the Nepali Typing app; see the main [README](../README.md). The desktop
app starts this server by itself. To run only the API and converter page:

```bash
.venv/bin/python api/manage.py migrate
.venv/bin/python api/manage.py runserver
```

Then open `http://127.0.0.1:8000/`. `text` may contain up to 100,000 characters.
