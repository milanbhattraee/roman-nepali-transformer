"""Everyday verb forms, generated from their stems.

The training data has few of the short forms used in chat (khayau, herina,
nagara), but Nepali verbs are regular enough to spell them out.
"""
from __future__ import annotations

_VIRAMA = "\u094d"

# Stems ending in a consonant: garnu, garyo, garera ...
_CONSONANT = """
gar=गर bas=बस her=हेर sun=सुन bol=बोल bujh=बुझ sodh=सोध lekh=लेख padh=पढ sik=सिक kin=किन
bech=बेच sak=सक par=पर lag=लाग mil=मिल bhet=भेट vet=भेट khoj=खोज rakh=राख khel=खेल sut=सुत
uth=उठ hid=हिँड hidd=हिँड chal=चल pug=पुग bhan=भन van=भन chod=छोड chhod=छोड khol=खोल hal=हाल
jit=जित har=हार ban=बन mar=मर tir=तिर ghum=घुम nach=नाच chun=चुन phal=फाल fal=फाल
chut=छुट chhut=छुट bigr=बिग्र sapr=सप्र thak=थाक has=हाँस bhag=भाग vag=भाग
dekh=देख tan=तान pit=पिट jod=जोड tod=तोड phut=फुट fut=फुट chadh=चढ jhar=झर pas=पस nikl=निक्ल
"""
# Stems ending in a vowel: khanu, khayo, khaera ...
_VOWEL = "kha=खा di=दि li=लि"
# Stems that add u: aaunu, aayo, aaera ...
_U = """
aa=आ banaa=बना bana=बना patha=पठा lya=ल्या bola=बोला samjha=सम्झा pa=पा pi=पि ga=गा chala=चला
paka=पका sika=सिका dekha=देखा laga=लगा ghuma=घुमा bujha=बुझा bacha=बचा kama=कमा cha=चा hara=हरा
"""

# Endings that begin with a consonant, shared by all verbs.
_PLAIN = {
    "nu": "नु", "ne": "ने", "nus": "नुस्", "nuhos": "नुहोस्", "nuhuncha": "नुहुन्छ",
    "nuhunna": "नुहुन्न", "nubhayo": "नुभयो", "nuvayo": "नुभयो", "nubhaeko": "नुभएको",
    "nuparcha": "नुपर्छ", "nuparyo": "नुपर\u094d\u200dयो",
    "nuparne": "नुपर्ने",
}
_PRESENT = {"chu": "छु", "cha": "छ", "chau": "छौ", "chan": "छन्", "thyo": "थ्यो", "the": "थे"}
_ONGOING = {
    "dina": "दिनँ", "daina": "दैन", "dainau": "दैनौ", "dainan": "दैनन्", "dai": "दै", "da": "दा",
    "daichu": "दैछु", "daicha": "दैछ", "daichau": "दैछौ", "daichan": "दैछन्",
}
# After a consonant these are vowel signs; after a vowel, letters of their own.
_PAST = {
    "e": ("े", "ए"), "ena": ("ेन", "एन"), "eko": ("ेको", "एको"), "era": ("ेर", "एर"),
    "ina": ("िनँ", "इनँ"), "iyo": ("ियो", "इयो"), "aula": ("ौँला", "औँला"),
    "idinu": ("िदिनु", "इदिनु"), "idinus": ("िदिनुस्", "इदिनुस्"), "ideu": ("िदेऊ", "इदेऊ"),
    "iraheko": ("िरहेको", "इरहेको"), "isakyo": ("िसक्यो", "इसक्यो"),
}
_NEGATABLE = ("nu", "ne", "nus", "nuhos", "a", "u", "e", "eko", "era")


def _parse(table: str) -> list[tuple[str, str]]:
    return [tuple(item.split("=")) for item in table.split()]


def _forms() -> dict[str, str]:
    forms: dict[str, str] = {}

    def add(stem: str, ending: str, word: str) -> None:
        for ch in {ending, ending.replace("ch", "chh"), ending.replace("ch", "x")}:
            forms.setdefault(stem + ch, word)
            if ending in _NEGATABLE:
                forms.setdefault("na" + stem + ch, "न" + word)

    for stem, dev in _parse(_CONSONANT):
        for ending, tail in {**_PLAIN, **_PRESENT, **_ONGOING, "na": "न"}.items():
            add(stem, ending, dev + _VIRAMA + tail)
        joiner = _VIRAMA + ("\u200d" if dev.endswith("र") and not dev.endswith("्र") else "")
        add(stem, "yo", dev + joiner + "यो")
        for ending in ("yau", "eu"):
            add(stem, ending, dev + joiner + "यौ")
        add(stem, "a", dev)
        for ending, (sign, _) in _PAST.items():
            add(stem, ending, dev + sign)

    for table, link in ((_VOWEL, ""), (_U, "u")):
        for stem, dev in _parse(table):
            u = "उ" if link else ""
            for ending, tail in _PLAIN.items():
                add(stem + link, ending, dev + u + tail)
            for ending, tail in _PRESENT.items():
                nasal = "उँ" if link else "न्"
                add(stem + link + "n", ending, dev + nasal + tail)
                if link:  # the n is often left out: aauchu
                    add(stem + link, ending, dev + nasal + tail)
            for ending, tail in _ONGOING.items():
                add(stem + link, ending, dev + u + "ँ" + tail)
            add(stem, "u", dev + "ऊ")
            add(stem, "yo", dev + "यो")
            for ending in ("yau", "yeu"):
                add(stem, ending, dev + "यौ")
            for ending, (_, letters) in _PAST.items():
                add(stem, ending, dev + letters)
                if ending[0] == "e":
                    add(stem, "y" + ending, dev + letters)
    return forms


VERB_FORMS = _forms()
