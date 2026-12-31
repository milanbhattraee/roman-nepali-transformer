# Nepali Typing

Type Roman Nepali in any program (Gmail, Chrome, Word, chat apps) and it turns
into Devanagari as you go. Everything runs on your own computer; nothing you type
is sent anywhere.

    k xa khabar?  ma ghar ma chu.   ->   के छ खबर?  म घर मा छु।

## Using it

| Do this | Result |
| --- | --- |
| Type a word, then Space, Enter, `,` `?` or `!` | The word becomes Devanagari |
| Press `1`-`5` while the suggestions show | Use that suggestion; the app remembers your choice |
| Press `0` while the suggestions show | Keep the word in Roman letters |
| Ctrl+Alt+N (Mac: ⌃⌥N), or the tray icon | Switch between Nepali and English |

A word followed by a full stop converts at the next space, so `gmail.com` and
email addresses stay as they are. The tray menu has options for `।` and for
१२३ digits, and opens a page for converting longer texts.

**Mac, first start:** macOS asks for *Accessibility* permission, which any app
needs to type into other apps. Allow "Nepali Typing" in System Settings >
Privacy & Security > Accessibility; the app starts working within a second.
After re-building the app, remove the old entry there and allow it again.

**Switch it off** (hotkey) when writing English or code. Password fields are
skipped: by macOS itself, and on Windows by asking the focused field.

## Model files

The trained model is not part of this repository. To run or build the app, `models/`
also needs:

| File | Where it comes from |
| --- | --- |
| `word_dictionary.json`, `last_checkpoint.pt` | `train.py` |
| `engine.npz` | `python3 tools/export_weights.py` (needs PyTorch) |
| `wordlist.npz` | `python3 tools/build_wordlist.py` (needs `data/roman_nepali_clean.csv`) |

## Running and building

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
    .venv/bin/python run_app.py

* Mac app: `packaging/build_mac.sh`
* Windows app: double-click `packaging/build_windows.bat` on a Windows PC. Windows
  programs cannot be built on a Mac.
* Both on GitHub: `.github/workflows/build.yml` builds, tests and uploads them, but
  only if the model files are in the repository.

The builds are not signed with a paid developer certificate, so on other people's
computers Windows SmartScreen and macOS Gatekeeper will show a warning.

## How it works

    keyboard hook -> typing session -> Django on 127.0.0.1 -> engine
    (desktop/mac.py,  (desktop/        (api/)                 (engine/)
     windows.py)       session.py)

While you type, a background thread asks Django for suggestions after each letter,
so the answer is normally ready before you press Space. The engine tries, in order:
your own choices, everyday words and verb forms, the training dictionary, a known word plus an
ending (`gharma`), and then the neural model.

The model is the trained one from `models/last_checkpoint.pt`, unchanged. It runs on
NumPy instead of PyTorch, with a key/value cache, which is faster and keeps the app
small.

| API | Body | Answer |
| --- | --- | --- |
| `POST /api/translate/` | `{"text": "k xa"}` | `{"translation": "के छ"}` |
| `POST /api/suggest/` | `{"word": "ramro", "previous": "", "limit": 5}` | `{"suggestions": [...]}` |
| `POST /api/words/` | `{"roman": "...", "devanagari": "..."}` | remembers a spelling (`DELETE` forgets it) |

## Accuracy

| | Original `predict.py` | This app |
| --- | --- | --- |
| 95 common words, scored before any fixes to them | 52% | 86% (94% in the top 5) |
| 30 chat sentences (125 words), scored before any fixes to them | not measured | 92% |
| One unseen word, Apple M2 | about 33 ms (CPU) | about 9 ms |

The original beam search stopped as soon as five candidates were finished, which cut
words short (kathmandu -> काठमाण). `engine/transformer.py` keeps searching while a
better result is still possible. Candidates are then ranked using
`data/roman_nepali_clean.csv`, stored as a 7 MB fingerprint.

To fix or add words for everyone, edit `engine/common_words.txt`.

After re-training, run `python3 tools/export_weights.py`. After changing the CSV, run
`python3 tools/build_wordlist.py`.

## Tests

    .venv/bin/python -m unittest tests.test_engine tests.test_session tests.test_platform
    .venv/bin/python api/manage.py test roman_nepali_api
    python3 -m unittest tests.test_inference      # original model code, needs PyTorch
