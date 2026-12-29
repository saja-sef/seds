"""Approximate venue coordinates (venues.csv has none). Matched by keyword, first match wins."""
import unicodedata

_COORDS = [
    ("aquatics", 48.9230, 2.3553), ("bercy", 48.8386, 2.3786), ("bordeaux", 44.8973, -0.5615),
    ("champ de mars", 48.8531, 2.3022), ("versailles", 48.8049, 2.1204), ("chateauroux", 46.8103, 1.6911),
    ("eiffel", 48.8560, 2.2970), ("elancourt", 48.7912, 1.9618), ("geoffroy", 45.4608, 4.3903),
    ("grand palais", 48.8661, 2.3125), ("hotel de ville", 48.8564, 2.3522), ("invalides", 48.8567, 2.3126),
    ("beaujoire", 47.2561, -1.5247), ("concorde", 48.8656, 2.3212), ("bourget", 48.9347, 2.4266),
    ("golf", 48.7546, 2.0752), ("lyon", 45.7653, 4.9821), ("marina", 43.2694, 5.3740),
    ("marseille", 43.2699, 5.3959), ("nice", 43.7050, 7.1926), ("north paris", 48.9710, 2.5209),
    ("princes", 48.8414, 2.2530), ("mauroy", 50.6119, 3.1305), ("alexandre iii", 48.8638, 2.3135),
    ("chapelle", 48.8995, 2.3600), ("roland", 48.8470, 2.2492), ("bmx", 48.7880, 2.0350),
    ("velodrome", 48.7884, 2.0346), ("south paris", 48.8305, 2.2880), ("stade de france", 48.9245, 2.3601),
    ("tahiti", -17.8473, -149.2671), ("trocadero", 48.8616, 2.2893), ("vaires", 48.8617, 2.6344),
    ("yves", 48.9293, 2.2477),
]


def _plain(text):
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


def locate(venue):
    name = _plain(venue)
    for key, lat, lon in _COORDS:
        if key in name:
            return lat, lon
    return None, None
