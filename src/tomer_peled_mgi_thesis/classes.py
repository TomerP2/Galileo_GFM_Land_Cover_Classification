"""Merged land-cover classes of the thesis and the remapping of reference-dataset classes.

The thesis uses 7 merged classes (class remapping table of the proposal). Class number 0
means "no class": an unlabelled context pixel or a cell labelled "Not sure". The
WorldCover testing dataset will get its own mapping here when it is added.
"""

import numpy as np
import pandas as pd

# Merged class numbers and names (1..7); 0 = unlabelled.
MERGED_CLASSES = {1: "Bare", 2: "Crops", 3: "Herbaceous", 4: "Shrubs", 5: "Trees", 6: "Built-up", 7: "Water"}
CLASS_NAMES = list(MERGED_CLASSES.values())

# Geo-Wiki 2015 class name -> merged class number (training column of the remapping table).
# "Lichen and moss" is not in the training column; it follows the validation/testing column.
GEOWIKI_TO_MERGED = {
    "bare": 1, "burnt": 1, "snow and ice": 1,
    "crops": 2, "fallow/shifting cultivation": 2,
    "grassland": 3, "wetland (herbaceous)": 3, "Lichen and moss": 3,
    "shrub": 4, "tree": 5, "urban/built-up": 6, "water": 7,
    "Not sure": 0,
}


def class_lookup(class_labels: pd.DataFrame, mapping: dict[str, int] = GEOWIKI_TO_MERGED) -> np.ndarray:
    """Build a lookup array from source class ID to merged class number.

    Index the result with a raster of source class IDs to reclassify it (see `reclassify`).
    Source ID 0 (no label, e.g. the context margin) and IDs not in `class_labels` map to 0.

    Args:
        class_labels: Source classes with columns `class_id` (int) and `class_name` (str).
        mapping: Source class name -> merged class number (0 = unlabelled).

    Returns:
        uint8 array of length `max(class_id) + 1`; position `class_id` holds the merged number.

    Raises:
        ValueError: If a source class name has no entry in `mapping`.

    Examples:
        >>> labels = pd.DataFrame({"class_id": [3024, 3034], "class_name": ["tree", "Not sure"]})
        >>> lookup = class_lookup(labels)
        >>> int(lookup[3024]), int(lookup[3034]), int(lookup[0])
        (5, 0, 0)
    """
    unmapped = set(class_labels.class_name) - set(mapping)
    if unmapped:
        raise ValueError(f"Source classes without a merged class: {unmapped}")
    lookup = np.zeros(int(class_labels.class_id.max()) + 1, np.uint8)
    lookup[class_labels.class_id.to_numpy()] = class_labels.class_name.map(mapping).to_numpy()
    return lookup


def reclassify(source_ids: np.ndarray, lookup: np.ndarray) -> np.ndarray:
    """Reclassify an array of source class IDs into merged class numbers.

    Args:
        source_ids: Integer array of any shape with source class IDs (0 = unlabelled).
        lookup: Lookup array from `class_lookup`.

    Returns:
        A new uint8 array of the same shape with merged class numbers (0 = unlabelled).

    Examples:
        >>> lookup = np.array([0, 0, 5, 0], np.uint8)
        >>> reclassify(np.array([[0, 2], [3, 2]]), lookup).tolist()
        [[0, 5], [0, 5]]
    """
    return lookup[source_ids]


def merge_class_counts(
    sites: pd.DataFrame, class_labels: pd.DataFrame, mapping: dict[str, int] = GEOWIKI_TO_MERGED,
) -> pd.DataFrame:
    """Sum per-site source class counts into merged class counts.

    Args:
        sites: One row per site with `sampleid`, `longitude`, `latitude` and a count column
            `class_<class_id>` for every row of `class_labels` (as from `geowiki.summarize_sites`).
        class_labels: Source classes with columns `class_id` and `class_name`.
        mapping: Source class name -> merged class number (0 = unlabelled).

    Returns:
        A new frame with `sampleid`, `longitude`, `latitude`, `unlabelled` and one count column
        per merged class name (`CLASS_NAMES` order), with the index of `sites`.

    Raises:
        ValueError: If a source class name has no entry in `mapping`.

    Examples:
        >>> labels = pd.DataFrame({"class_id": [1, 2, 3], "class_name": ["tree", "shrub", "Not sure"]})
        >>> sites = pd.DataFrame({"sampleid": [7], "longitude": [20.0], "latitude": [0.0],
        ...                       "class_1": [60], "class_2": [30], "class_3": [10]})
        >>> merge_class_counts(sites, labels)[["unlabelled", "Shrubs", "Trees", "Water"]].iloc[0].tolist()
        [10, 30, 60, 0]
    """
    unmapped = set(class_labels.class_name) - set(mapping)
    if unmapped:
        raise ValueError(f"Source classes without a merged class: {unmapped}")
    number_to_name = {0: "unlabelled", **MERGED_CLASSES}
    merged = {
        name: sites[[f"class_{cid}" for cid, cname in zip(class_labels.class_id, class_labels.class_name)
                     if mapping[cname] == number]].sum(axis=1).astype("int64")  # a class without sources sums to 0.0
        for number, name in number_to_name.items()
    }
    return pd.concat([sites[["sampleid", "longitude", "latitude"]], pd.DataFrame(merged)], axis=1)
