"""Seven aircraft classes for the RarePlanes synthetic training images.

Attributes come from the public RarePlanes conversion table. The synthetic XML
stores the make as category3 plus category4, not propulsion or engine count.
"""

CLASSES = [
    "small_single_prop",
    "small_multi_prop",
    "small_jet",
    "medium_prop",
    "medium_twin_jet",
    "large_twin_jet",
    "large_quad_jet",
]

# make -> (FAA wingspan class, propulsion, number of engines)
# Source: RarePlanes tools/synthetic_to_observed_conversion_table.csv
MAKES = {
    "Dornier_Do-228": (2, "propeller", 2),
    "Douglas_DC-3": (3, "propeller", 2),
    "Airbus_A-340": (5, "jet", 4),
    "Airbus_A300": (4, "jet", 2),
    "Airbus_A330-300": (5, "jet", 2),
    "Airbus_A380": (6, "jet", 4),
    "Airbus_A380-800": (6, "jet", 4),
    "Boeing_707": (4, "jet", 4),
    "Boeing_747": (5, "jet", 4),
    "Boeing_747-200": (5, "jet", 4),
    "Boeing_747-400": (5, "jet", 4),
    "Boeing_757-300": (4, "jet", 2),
    "Boeing_767": (4, "jet", 2),
    "Boeing_767-200": (4, "jet", 2),
    "Boeing_767-400": (4, "jet", 2),
    "Boeing_777-300": (5, "jet", 2),
    "LockheedCorp_L-1011-TriStar": (4, "jet", 3),
    "McDonnellDouglas_MD-11": (4, "jet", 3),
    "Tupolev_154": (4, "jet", 3),
    "ATR_ATR-72": (3, "propeller", 2),
    "Airbus_A-319": (3, "jet", 2),
    "Airbus_A320": (3, "jet", 2),
    "BAE_146-100": (3, "jet", 4),
    "BAE_146-300": (3, "jet", 4),
    "Boeing_717-200": (3, "jet", 2),
    "Boeing_727": (3, "jet", 3),
    "Boeing_727-100": (3, "jet", 3),
    "Boeing_737": (3, "jet", 2),
    "Boeing_737-200": (3, "jet", 2),
    "Boeing_737-300": (3, "jet", 2),
    "Boeing_BBJ-2": (3, "jet", 2),
    "Bombardier_BD-700-GlobalExpress": (3, "jet", 2),
    "Bombardier_CRJ-705": (2, "jet", 2),
    "Bombardier_Challenger-300": (2, "jet", 2),
    "Bombardier_Challenger-604": (2, "jet", 2),
    "Cessna_Citation-CJ4": (2, "jet", 2),
    "Dassault_Falcon-2000": (2, "jet", 3),
    "Dassault_Falcon-900": (2, "jet", 2),
    "DeHavillandCanada_DHC-3-Otter": (2, "propeller", 1),
    "Embraer_ERJ-135": (2, "jet", 2),
    "Embraer_Legacy": (2, "jet", 2),
    "Fokker_100": (3, "jet", 2),
    "Gulfstream_G200": (2, "jet", 2),
    "Gulfstream_GIII": (2, "jet", 2),
    "HBC_Hawker-4000": (2, "jet", 2),
    "McDonnellDouglas_DC-9-30": (3, "jet", 2),
    "Cessna": (2, "jet", 2),
    "SudAviation_Caravelle": (3, "jet", 2),
    "Bombardier_Learjet": (1, "jet", 2),
    "Cessna_170": (1, "propeller", 1),
    "Cessna_172": (1, "propeller", 1),
    "Cessna_310": (1, "propeller", 2),
    "Dassault_Falcon-100": (1, "jet", 2),
    "DeHavillandCanada_DHC-2-Beaver": (1, "propeller", 1),
    "Let_L-200Morova": (1, "propeller", 2),
    "PiperAircraft_PA-28": (1, "propeller", 1),
    "Tupolev_Tu-204": (4, "jet", 2),
}

RULES = "rareplanes-faa-v1"
MIN_SIDE = 8


def class_name(faa, propulsion, engines):
    """Map one aircraft's attributes to a class name, or None when it is excluded."""
    propulsion = str(propulsion).strip().lower()
    faa = int(faa)
    engines = int(engines)
    if propulsion == "propeller" and faa == 1 and engines == 1:
        return "small_single_prop"
    if propulsion == "propeller" and faa == 1 and engines >= 2:
        return "small_multi_prop"
    if propulsion == "jet" and faa == 1 and engines >= 1:
        return "small_jet"
    if propulsion == "propeller" and faa in (2, 3) and engines >= 1:
        return "medium_prop"
    if propulsion == "jet" and faa in (2, 3) and engines == 2:
        return "medium_twin_jet"
    if propulsion == "jet" and faa >= 4 and engines == 2:
        return "large_twin_jet"
    if propulsion == "jet" and faa >= 4 and engines == 4:
        return "large_quad_jet"
    return None


def classify_make(make):
    """Return a class name, 'excluded', or 'unknown'."""
    row = MAKES.get(make)
    if row is None:
        return "unknown"
    name = class_name(*row)
    if name is None:
        return "excluded"
    return name


def class_id(make):
    name = classify_make(make)
    if name not in CLASSES:
        return None
    return CLASSES.index(name)


def interior_box(xmin, ymin, xmax, ymax, width, height, min_side=MIN_SIDE):
    """Keep a box that is large enough and does not touch the image border."""
    if xmax - xmin < min_side or ymax - ymin < min_side:
        return False
    if xmin <= 0 or ymin <= 0 or xmax >= width - 1 or ymax >= height - 1:
        return False
    return True
