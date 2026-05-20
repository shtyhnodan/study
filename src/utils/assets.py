import argparse
from typing import Dict, List, Tuple, TypedDict

import numpy as np


class LabelConfig(TypedDict):
    cat_id: int
    color: str


NAME: str = "name"
CAT_ID: str = "cat_id"
COLOR: str = "color"


# General Label Info from MADOS
LABELS_CONFIG = [
    {NAME: "Marine Debris", CAT_ID: 1, COLOR: "red"},
    {NAME: "Dense Sargassum", CAT_ID: 2, COLOR: "green"},
    {NAME: "Sparse Floating Algae", CAT_ID: 3, COLOR: "limegreen"},
    {NAME: "Natural Organic Material", CAT_ID: 4, COLOR: "brown"},
    {NAME: "Ship", CAT_ID: 5, COLOR: "orange"},
    {NAME: "Oil Spill", CAT_ID: 6, COLOR: "thistle"},
    {NAME: "Marine Water", CAT_ID: 7, COLOR: "navy"},
    {NAME: "Sediment-Laden Water", CAT_ID: 8, COLOR: "gold"},
    {NAME: "Foam", CAT_ID: 9, COLOR: "purple"},
    {NAME: "Turbid Water", CAT_ID: 10, COLOR: "darkkhaki"},
    {NAME: "Shallow Water", CAT_ID: 11, COLOR: "darkturquoise"},
    {NAME: "Waves & Wakes", CAT_ID: 12, COLOR: "bisque"},
    {NAME: "Oil Platform", CAT_ID: 13, COLOR: "dimgrey"},
    {NAME: "Jellyfish", CAT_ID: 14, COLOR: "hotpink"},
    {NAME: "Sea snot", CAT_ID: 15, COLOR: "yellow"},
]

# Mapping generation from one source
mados_cat_mapping = {item[NAME]: item[CAT_ID] for item in LABELS_CONFIG}
mados_color_mapping = {item[NAME]: item[COLOR] for item in LABELS_CONFIG}
labels = [item[NAME] for item in LABELS_CONFIG]

# S2 band mapping
S2_BAND_MAPPING = {
    "nm440": 0,
    "nm490": 1,
    "nm560": 2,
    "nm665": 3,
    "nm705": 4,
    "nm740": 5,
    "nm783": 6,
    "nm842": 7,
    "nm865": 8,
    "nm1600": 9,
    "nm2200": 10,
    "Class": 11,
    "Confidence": 12,
    "Report": 13,
}

# Confidence levels
CONF_MAPPING = {"High": 1, "Moderate": 2, "Low": 3}

# Report distances
REPORT_MAPPING = {"Very close": 1, "Away": 2, "No": 3}


def generate_mappings() -> Tuple[Dict[str, int], Dict[str, str], List[str]]:
    """Generate cat & color mappings from general config.

    Returns:
        Tuple[(cat_mapping, color_mapping, labels_list)]
    """
    return (
        {l[NAME]: l[CAT_ID] for l in LABELS_CONFIG},
        {l[NAME]: l[COLOR] for l in LABELS_CONFIG},
        [l[NAME] for l in LABELS_CONFIG],
    )


def cat_map(x: str, default: int = -1) -> int:
    """Return class-ID for label

    Args:
        x: label class name (for example, "Marine Debris")
        default: Default value for unknown keys

    Returns:
        Integer class ID

    Raises:
        KeyError
    """
    return mados_cat_mapping.get(x, default)


cat_mapping_vec = np.vectorize(cat_map)


def bool_flag(s: str) -> bool:
    """Parse boolean arguments from the command line.

    Accepts: on/off, true/false, 1/0 (with any upper-case variant)

    Args:
        s: String representation of boolean value

    Raises:
        argparse.ArgumentTypeError: If string is not recognized
    """
    FALSY_STRINGS = {"off", "false", "0"}
    TRUTHY_STRINGS = {"on", "true", "1"}
    if s.lower() in FALSY_STRINGS:
        return False
    elif s.lower() in TRUTHY_STRINGS:
        return True
    else:
        raise argparse.ArgumentTypeError("invalid value for a boolean flag")
