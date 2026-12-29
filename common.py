"""Data loading, cleaning and feature engineering shared by train.py and app.py."""
import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent / "data"))
GAMES_DATE = pd.Timestamp("2024-07-26")  # opening ceremony, used to compute age
MEDAL_TYPES = ["Gold Medal", "Silver Medal", "Bronze Medal"]

FILES = {
    "athletes": ["code", "name", "gender", "country_code", "height", "weight", "disciplines",
                 "events", "birth_date", "coach"],
    "medals": ["medal_type", "medal_date", "discipline", "event", "country_code"],
    "medallists": ["medal_type", "code_athlete", "country_code", "discipline"],
    "events": ["event", "sport"],
    "schedules": ["start_date", "end_date", "discipline", "event", "phase", "venue"],
    "venues": ["venue", "sports"],
    "nocs": ["code", "country"],
}

_CONTINENTS = {
    "Africa": "ALG ANG BDI BEN BOT BUR CAF CGO CHA CIV CMR COD COM CPV DJI EGY ERI ETH GAB GAM GBS GEQ GHA GUI "
              "KEN LBA LBR LES MAD MAR MAW MLI MOZ MRI MTN NAM NGR NIG RSA RWA SEN SEY SLE SOM SSD STP SUD SWZ "
              "TAN TOG TUN UGA ZAM ZIM",
    "Americas": "ANT ARG ARU BAH BAR BER BIZ BOL BRA CAN CAY CHI COL CRC CUB DMA DOM ECU ESA GRN GUA GUY HAI HON "
                "ISV IVB JAM LCA MEX NCA PAN PAR PER PUR SKN SUR TTO URU USA VEN VIN",
    "Asia": "AFG BAN BHU BRN BRU CAM CHN HKG INA IND IRI IRQ JOR JPN KAZ KGZ KOR KSA KUW LAO LBN MAC MAS MDV MGL "
            "MYA NEP OMA PAK PHI PLE PRK QAT SGP SRI SYR THA TJK TKM TLS TPE UAE UZB VIE YEM",
    "Europe": "ALB AND ARM AUT AZE BEL BIH BUL CRO CYP CZE DEN ESP EST FIN FRA GBR GEO GER GRE HUN IRL ISL ISR ITA "
              "KOS LAT LIE LTU LUX MDA MKD MLT MNE MON NED NOR POL POR ROU SLO SMR SRB SUI SVK SWE TUR UKR",
    "Oceania": "ASA AUS COK FIJ FSM GUM KIR MHL NRU NZL PLW PNG SAM SOL TGA TUV VAN",
}
NOC_CONTINENT = {noc: cont for cont, codes in _CONTINENTS.items() for noc in codes.split()}

# IOC codes that differ from ISO-3 (needed by the choropleth map)
_ISO_FIX = dict(p.split(":") for p in (
    "ALG:DZA ANG:AGO ANT:ATG ARU:ABW ASA:ASM BAH:BHS BAN:BGD BAR:BRB BER:BMU BHU:BTN BIZ:BLZ BOT:BWA BRN:BHR "
    "BRU:BRN BUL:BGR BUR:BFA CAM:KHM CAY:CYM CGO:COG CHA:TCD CHI:CHL CRC:CRI CRO:HRV DEN:DNK ESA:SLV FIJ:FJI "
    "GAM:GMB GBS:GNB GEQ:GNQ GER:DEU GRE:GRC GRN:GRD GUA:GTM GUI:GIN HAI:HTI HON:HND INA:IDN IRI:IRN ISV:VIR "
    "IVB:VGB KOS:XKX KSA:SAU KUW:KWT LAT:LVA LBA:LBY LES:LSO MAD:MDG MAS:MYS MAW:MWI MGL:MNG MON:MCO MRI:MUS "
    "MTN:MRT MYA:MMR NCA:NIC NED:NLD NEP:NPL NGR:NGA NIG:NER OMA:OMN PAR:PRY PHI:PHL PLE:PSE POR:PRT PUR:PRI "
    "RSA:ZAF SAM:WSM SEY:SYC SKN:KNA SLO:SVN SOL:SLB SRI:LKA SUD:SDN SUI:CHE TAN:TZA TGA:TON TOG:TGO TPE:TWN "
    "UAE:ARE URU:URY VAN:VUT VIE:VNM VIN:VCT ZAM:ZMB ZIM:ZWE"
).split())


def iso3(noc):
    return _ISO_FIX.get(noc, noc)


def parse_list(value):
    """The CSVs store lists as text, e.g. "['Judo']"."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        return [str(x) for x in parsed] if isinstance(parsed, (list, tuple)) else [str(parsed)]
    except (ValueError, SyntaxError):
        return [value]


def load_data(data_dir=DATA_DIR):
    data = {}
    for name, required in FILES.items():
        path = Path(data_dir) / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run `python download_data.py` first (see README).")
        frame = pd.read_csv(path)
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"{name}.csv lacks columns {missing}. Found: {list(frame.columns)}")
        data[name] = frame

    a = data["athletes"]
    if "current" in a.columns:
        a = a[a["current"].astype(str).str.lower() != "false"]
    a = a.drop_duplicates("code").copy()
    a["discipline_list"] = a["disciplines"].apply(parse_list)
    a["event_list"] = a["events"].apply(parse_list)
    a["sport"] = a["discipline_list"].str[0].fillna("Unknown")
    a["age"] = (GAMES_DATE - pd.to_datetime(a["birth_date"], errors="coerce")).dt.days / 365.25
    for col in ["height", "weight"]:  # 0 means "not recorded"
        a[col] = pd.to_numeric(a[col], errors="coerce").where(lambda s: s > 0)
    a["continent"] = a["country_code"].map(NOC_CONTINENT).fillna("Other")
    data["athletes"] = a

    data["medals"] = data["medals"].assign(
        continent=data["medals"]["country_code"].map(NOC_CONTINENT).fillna("Other"))

    s = data["schedules"].copy()
    for col in ["start_date", "end_date"]:
        s[col] = pd.to_datetime(s[col], errors="coerce", utc=True).dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    data["schedules"] = s.dropna(subset=["start_date", "end_date"])
    return data


NUMERIC = ["age", "height", "weight", "n_events", "delegation_size", "sport_delegation", "sport_field"]
CATEGORICAL = ["gender", "sport", "continent"]
FEATURES = NUMERIC + CATEGORICAL


def build_features(data):
    """One row per athlete. Every feature is known BEFORE competition (no result leakage)."""
    a = data["athletes"].copy()
    a["n_events"] = a["event_list"].str.len().clip(lower=1)
    a["delegation_size"] = a.groupby("country_code")["code"].transform("size")
    a["sport_delegation"] = a.groupby(["country_code", "sport"])["code"].transform("size")
    a["sport_field"] = a.groupby("sport")["code"].transform("size")
    winners = set(data["medallists"]["code_athlete"].dropna().astype(str).str.replace(r"\.0$", "", regex=True))
    a["won_medal"] = a["code"].astype(str).str.replace(r"\.0$", "", regex=True).isin(winners).astype(int)
    # Teammates share their result, so they must stay in the same split
    a["group"] = a["country_code"].astype(str) + "|" + a["sport"].astype(str)
    X = a[FEATURES].copy()
    X[NUMERIC] = X[NUMERIC].astype(float)
    X[CATEGORICAL] = X[CATEGORICAL].fillna("Unknown").astype(str)
    return X, a["won_medal"], a["group"]


def reference_stats(X):
    """Training distribution summary, used for explanations and drift monitoring."""
    ref = {}
    for c in NUMERIC:
        s = X[c].dropna()
        ref[c] = {"median": float(s.median()) if len(s) else np.nan,
                  "mean": float(s.mean()) if len(s) else np.nan,
                  "std": float(s.std()) if len(s) > 1 else 0.0}
    for c in CATEGORICAL:
        ref[c] = {"mode": X[c].mode().iat[0]}
    return ref
