"""Complete 40-class UHaT Urdu character metadata: Unicode glyphs, phonetic IPA, and stroke families."""

UHAT_CHARACTER_META = {
    "alif": {"glyph": "ا", "urdu_name": "الف", "ipa": "/ə/, /ɑː/", "family": "Vertical Stroke"},
    "alif mad aa": {"glyph": "آ", "urdu_name": "الف مد آ", "ipa": "/ɑː/", "family": "Vertical + Maddah"},
    "ayn": {"glyph": "ع", "urdu_name": "عین", "ipa": "/ʔ/, /ə/", "family": "Guttural Curve"},
    "baa": {"glyph": "ب", "urdu_name": "بے", "ipa": "/b/", "family": "Boat Dish (1 Dot Below)"},
    "bari yaa": {"glyph": "ے", "urdu_name": "بڑی یے", "ipa": "/eː/, /ɛː/", "family": "Reverse Tail"},
    "cheey": {"glyph": "چ", "urdu_name": "چے", "ipa": "/tʃ/", "family": "Jeem Bowl (3 Dots)"},
    "choti yaa": {"glyph": "ی", "urdu_name": "چھوٹی یے", "ipa": "/iː/, /j/", "family": "Deep Swan Curve"},
    "daal": {"glyph": "د", "urdu_name": "دال", "ipa": "/d̪/", "family": "Hinged Arc"},
    "dhaal": {"glyph": "ڈ", "urdu_name": "ڈال", "ipa": "/ɖ/", "family": "Retroflex Arc (Toi)"},
    "faa": {"glyph": "ف", "urdu_name": "فے", "ipa": "/f/", "family": "Looped Dish (1 Dot)"},
    "gaaf": {"glyph": "گ", "urdu_name": "گاف", "ipa": "/ɡ/", "family": "Double-Bar Kaaf"},
    "ghain": {"glyph": "غ", "urdu_name": "غین", "ipa": "/ɣ/", "family": "Guttural Curve (1 Dot)"},
    "haa1": {"glyph": "ح", "urdu_name": "بڑی حے", "ipa": "/h/", "family": "Unpointed Jeem Bowl"},
    "haa2": {"glyph": "ہ", "urdu_name": "چھوٹی ہے", "ipa": "/ɦ/", "family": "Hook / Gol Haa"},
    "haa3": {"glyph": "ھ", "urdu_name": "دو چشمی ھے", "ipa": "/ʰ/ asp.", "family": "Two-Eyed Loop"},
    "hamza": {"glyph": "ء", "urdu_name": "ہمزہ", "ipa": "/ʔ/", "family": "Glottal Epigraph"},
    "jeem": {"glyph": "ج", "urdu_name": "جیم", "ipa": "/dʒ/", "family": "Jeem Bowl (1 Dot)"},
    "kaaf": {"glyph": "ک", "urdu_name": "کاف", "ipa": "/k/", "family": "Diagonal Mark Kaaf"},
    "khaa": {"glyph": "خ", "urdu_name": "خے", "ipa": "/x/", "family": "Jeem Bowl (Top Dot)"},
    "laam": {"glyph": "ل", "urdu_name": "لام", "ipa": "/l/", "family": "Ascender Hook"},
    "meem": {"glyph": "م", "urdu_name": "میم", "ipa": "/m/", "family": " knotted Head + Descender"},
    "noon": {"glyph": "ن", "urdu_name": "نون", "ipa": "/n/", "family": "Deep Cup (Center Dot)"},
    "noonghunna": {"glyph": "ں", "urdu_name": "نون غنہ", "ipa": "/◌̃/ nasal", "family": "Dotless Nasal Cup"},
    "paa": {"glyph": "پ", "urdu_name": "پے", "ipa": "/p/", "family": "Boat Dish (3 Dots Below)"},
    "qaaf": {"glyph": "ق", "urdu_name": "قاف", "ipa": "/q/", "family": "Looped Cup (2 Dots)"},
    "raa": {"glyph": "ر", "urdu_name": "رے", "ipa": "/r/", "family": "Slanted Crescent"},
    "rhraa": {"glyph": "ڑ", "urdu_name": "ڑے", "ipa": "/ɽ/", "family": "Retroflex Crescent (Toi)"},
    "seen": {"glyph": "س", "urdu_name": "سین", "ipa": "/s/", "family": "Three-Tooth Bowl"},
    "seey": {"glyph": "ث", "urdu_name": "ثے", "ipa": "/s/", "family": "Boat Dish (3 Dots Above)"},
    "sheen": {"glyph": "ش", "urdu_name": "شین", "ipa": "/ʃ/", "family": "Three-Tooth Bowl (3 Dots)"},
    "swaad": {"glyph": "ص", "urdu_name": "صاد", "ipa": "/s/", "family": "Teardrop Loop + Bowl"},
    "taa": {"glyph": "ت", "urdu_name": "تے", "ipa": "/t̪/", "family": "Boat Dish (2 Dots Above)"},
    "ttaa": {"glyph": "ٹ", "urdu_name": "ٹے", "ipa": "/ʈ/", "family": "Retroflex Dish (Toi)"},
    "twa": {"glyph": "ط", "urdu_name": "طوئے", "ipa": "/t̪/", "family": "Mast + Teardrop Base"},
    "waw": {"glyph": "و", "urdu_name": "واؤ", "ipa": "/ʋ/, /oː/, /uː/", "family": "Closed Head + Tail"},
    "zaaa": {"glyph": "ز", "urdu_name": "زے", "ipa": "/z/", "family": "Slanted Crescent (1 Dot)"},
    "zaal": {"glyph": "ذ", "urdu_name": "ذال", "ipa": "/z/", "family": "Hinged Arc (1 Dot)"},
    "zhaa": {"glyph": "ژ", "urdu_name": "ژے", "ipa": "/ʒ/", "family": "Slanted Crescent (3 Dots)"},
    "zwaa": {"glyph": "ظ", "urdu_name": "ظوئے", "ipa": "/z/", "family": "Mast + Teardrop (1 Dot)"},
    "zwaad": {"glyph": "ض", "urdu_name": "ضاد", "ipa": "/z/", "family": "Teardrop Loop (1 Dot)"},
}

EUROSAT_CLASS_META = [
    {"id": 0, "name": "AnnualCrop", "label": "Annual Crop", "code": "AGR-01", "spectrum": "Seasonal Cultivated Arable"},
    {"id": 1, "name": "Forest", "label": "Forest", "code": "FOR-02", "spectrum": "Dense Canopy Chlorophyll"},
    {"id": 2, "name": "HerbaceousVegetation", "label": "Herbaceous Veg.", "code": "VEG-03", "spectrum": "Scrubland & Natural Meadow"},
    {"id": 3, "name": "Highway", "label": "Highway", "code": "INF-04", "spectrum": "Linear Asphalt Corridor"},
    {"id": 4, "name": "Industrial", "label": "Industrial", "code": "IND-05", "spectrum": "High-Albedo Roof Complexes"},
    {"id": 5, "name": "Pasture", "label": "Pasture", "code": "PAS-06", "spectrum": "Managed Grazing Parcels"},
    {"id": 6, "name": "PermanentCrop", "label": "Permanent Crop", "code": "ORC-07", "spectrum": "Orchards & Vineyard Rows"},
    {"id": 7, "name": "Residential", "label": "Residential", "code": "URB-08", "spectrum": "Suburban Street Lattice"},
    {"id": 8, "name": "River", "label": "River", "code": "HYD-09", "spectrum": "Fluvial Meandering Channel"},
    {"id": 9, "name": "SeaLake", "label": "Sea / Lake", "code": "MAR-10", "spectrum": "Deep Pelagic Low-Reflectance"},
]


def get_character_info(name: str, idx: int) -> dict:
    key = name.strip().lower()
    meta = UHAT_CHARACTER_META.get(
        key,
        {"glyph": name[:2], "urdu_name": name, "ipa": "—", "family": "Calligraphic Form"},
    )
    return {
        "index": idx,
        "name": name,
        "glyph": meta["glyph"],
        "urdu_name": meta["urdu_name"],
        "ipa": meta["ipa"],
        "family": meta["family"],
    }
