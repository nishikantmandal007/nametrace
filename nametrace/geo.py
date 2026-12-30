# nametrace: Human name detection and demographic prediction package.
# Copyright (C) 2025 Paul Bose
# Licensed under the GNU General Public License v3 or later (see LICENSE).

"""Country -> UN M49 subregion mapping (labels match the region model)."""

SUBREGIONS = [
    "Australia and New Zealand", "Caribbean", "Central America", "Central Asia",
    "Eastern Africa", "Eastern Asia", "Eastern Europe", "Melanesia", "Micronesia",
    "Middle Africa", "Northern Africa", "Northern America", "Northern Europe",
    "Polynesia", "South America", "South-eastern Asia", "Southern Africa",
    "Southern Asia", "Southern Europe", "Western Africa", "Western Asia",
    "Western Europe",
]
SUB2IDX = {s: i for i, s in enumerate(SUBREGIONS)}

_GROUPS = {
    "Australia and New Zealand": "AU NZ",
    "Caribbean": "AG BB BS CU DM DO GD HT JM KN LC PR TT VC",
    "Central America": "BZ CR GT HN MX NI PA SV",
    "Central Asia": "KG KZ TJ TM UZ",
    "Eastern Africa": "BI DJ ER ET KE KM MG MU MW MZ RW SC SO SS TZ UG ZM ZW",
    "Eastern Asia": "CN HK JP KP KR MN MO TW",
    "Eastern Europe": "BG BY CZ HU MD PL RO RU SK UA",
    "Melanesia": "FJ NC PG SB VU",
    "Micronesia": "FM GU KI MH NR PW",
    "Middle Africa": "AO CD CF CG CM GA GQ ST TD",
    "Northern Africa": "DZ EG LY MA SD TN",
    "Northern America": "CA US",
    "Northern Europe": "DK EE FI GB IE IS LT LV NO SE",
    "Polynesia": "AS PF TO WS",
    "South America": "AR BO BR CL CO EC GY PE PY SR UY VE",
    "South-eastern Asia": "BN ID KH LA MM MY PH SG TH TL VN",
    "Southern Africa": "BW LS NA SZ ZA",
    "Southern Asia": "AF BD BT IN IR LK MV NP PK",
    "Southern Europe": "AD AL BA ES GR HR IT ME MK MT PT RS SI SM XK",
    "Western Africa": "BF BJ CI CV GH GM GN GW LR ML MR NE NG SL SN TG",
    "Western Asia": "AE AM AZ BH CY GE IL IQ JO KW LB OM PS QA SA SY TR YE",
    "Western Europe": "AT BE CH DE FR LI LU MC NL",
}
COUNTRY2SUB = {c: sub for sub, cs in _GROUPS.items() for c in cs.split()}

# Countries whose name statistics are dominated by large diaspora/expat
# populations; their evidence about a surname's *origin* is down-weighted.
HUB_COUNTRIES = {"US", "CA", "GB", "AU", "NZ", "AE", "SA", "QA", "KW", "OM", "BH", "SG", "MY",
                 "FJ", "MU", "TT", "GY", "SR", "HK", "MO", "MV"}

# Countries without their own per-country gender data borrow from the
# closest naming culture that has it.
OVERRIDE_ALIAS = {
    **{c: "GB" for c in "AU NZ ZA JM TT BB BS NG GH KE UG ZW ZM BW NA".split()},
    "CA": "US", "PR": "US",
    **{c: "ES" for c in "MX AR CO CL PE VE EC BO PY UY CR GT HN SV NI PA CU DO".split()},
    **{c: "PT" for c in "BR AO MZ CV".split()},
    **{c: "FR" for c in "MC SN CI CM MA DZ TN HT".split()},
    **{c: "IN" for c in "PK BD NP LK BT MV FJ MU".split()},
    **{c: "RU" for c in "KG UZ TJ TM".split()},
    **{c: "SA" for c in "AE QA KW OM BH JO SY LB IQ YE EG LY SD PS".split()},
    "LI": "CH", "SM": "IT", "AD": "ES", "CY": "GR", "TW": "CN", "HK": "CN", "MO": "CN",
}
