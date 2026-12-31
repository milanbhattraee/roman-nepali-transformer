# Build with:  pyinstaller packaging/app.spec --noconfirm
import sys
from pathlib import Path

ROOT = Path(SPECPATH).parent
sys.path[:0] = [str(ROOT), str(ROOT / "api")]

analysis = Analysis(
    [str(ROOT / "run_app.py")],
    pathex=[str(ROOT), str(ROOT / "api")],
    datas=[
        (str(ROOT / "models" / name), "models")
        for name in ("engine.npz", "wordlist.npz", "tokenizers.json", "word_dictionary.json")
    ]
    + [
        (str(ROOT / "engine" / "common_words.txt"), "engine"),
        (str(ROOT / "visuals"), "visuals"),
    ],
    hiddenimports=[
        "roman_nepali_api.apps",
        "roman_nepali_api.models",
        "roman_nepali_api.settings",
        "roman_nepali_api.urls",
        "roman_nepali_api.views",
        "roman_nepali_api.migrations.0001_initial",
        "engine",
    ]
    + (["comtypes.client", "comtypes.stream"] if sys.platform == "win32" else []),
    excludes=["torch", "pandas", "matplotlib", "tkinter", "PySide6.QtNetwork", "PySide6.QtQml"],
)
pyz = PYZ(analysis.pure)
icon = str(ROOT / "packaging" / ("icon.icns" if sys.platform == "darwin" else "icon.ico"))
exe = EXE(
    pyz, analysis.scripts, exclude_binaries=True, name="Nepali Typing", console=False, icon=icon
)
files = COLLECT(exe, analysis.binaries, analysis.datas, name="Nepali Typing")
if sys.platform == "darwin":
    app = BUNDLE(
        files,
        name="Nepali Typing.app",
        icon=icon,
        bundle_identifier="np.nepalityping.app",
        info_plist={"LSUIElement": True, "CFBundleShortVersionString": "1.0.0"},
    )
