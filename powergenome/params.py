"""
Parameters and settings
"""

import os
from pathlib import Path
from typing import List, Union

from dotenv import load_dotenv

from powergenome import __file__
from powergenome.resource_clusters import ClusterBuilder

# Not convinced this is the best way to set folder paths but it works!
powergenome_path = Path(__file__).parent
project_path = powergenome_path.parent

load_dotenv(dotenv_path=powergenome_path / ".env")


DATA_PATHS = {}
DATA_PATHS["results"] = project_path / "results"
DATA_PATHS["powergenome"] = project_path / "powergenome"
DATA_PATHS["data"] = project_path / "data"
DATA_PATHS["atb_storage_costs"] = DATA_PATHS["data"] / "NREL_ATB_battery_costs.csv"
DATA_PATHS["ipm_shapefiles"] = DATA_PATHS["data"] / "IPM Regions v617 04-05-17"
DATA_PATHS["tests"] = project_path / "tests"
DATA_PATHS["test_data"] = DATA_PATHS["tests"] / "data"
DATA_PATHS["settings"] = project_path / "settings"
DATA_PATHS["eia"] = DATA_PATHS["data"] / "eia"
DATA_PATHS["eia_860m"] = DATA_PATHS["eia"] / "860m"
DATA_PATHS["cost_multipliers"] = DATA_PATHS["data"] / "cost_multipliers"
DATA_PATHS["additional_techs"] = DATA_PATHS["data"] / "additional_technologies"
DATA_PATHS["coal_fgd"] = DATA_PATHS["data"] / "coal_fgd" / "fgd_output.csv"
DATA_PATHS["cpi_data"] = DATA_PATHS["data"] / "cpi_data" / "cpi_data.csv"

IPM_SHAPEFILE_PATH = DATA_PATHS["ipm_shapefiles"] / "IPM_Regions_201770405.shp"
IPM_GEOJSON_PATH = DATA_PATHS["data"] / "ipm_regions_simple.geojson"

# Dataset bundles may include metadata files alongside resource-group
# definitions. These filenames are never treated as resource groups during
# directory discovery.
RESOURCE_GROUP_MANIFEST_NAMES = frozenset({"manifest.json"})


def is_resource_group_manifest(path: Union[str, Path]) -> bool:
    """Return True if *path* is a reserved bundle manifest filename."""
    return Path(path).name.casefold() in RESOURCE_GROUP_MANIFEST_NAMES


SETTINGS = {}
SETTINGS["EFS_DATA"] = os.environ.get("EFS_DATA")
SETTINGS["RESOURCE_GROUPS"] = os.environ.get("RESOURCE_GROUPS")
SETTINGS["DISTRIBUTED_GEN_DATA"] = os.environ.get("DISTRIBUTED_GEN_DATA")
SETTINGS["RESOURCE_GROUP_PROFILES"] = os.environ.get("RESOURCE_GROUP_PROFILES")


def build_resource_clusters(
    group_path: Union[str, Path, List[Union[str, Path]]] = None,
    profile_path: Union[str, Path, List[Union[str, Path]]] = None,
    zone_set: str = None,
) -> ClusterBuilder:
    if not group_path:
        group_path = SETTINGS.get("RESOURCE_GROUPS")
    if not profile_path:
        profile_path = SETTINGS.get("RESOURCE_GROUP_PROFILES")
    if profile_path is not None:
        if isinstance(profile_path, list):
            profile_path = [Path(p) for p in profile_path]
        else:
            profile_path = Path(profile_path)
    if not group_path:
        cluster_builder = ClusterBuilder([])
    else:
        group_paths = group_path if isinstance(group_path, list) else [group_path]
        json_paths = [
            json_file
            for gp in group_paths
            for json_file in Path(gp, ".").glob("**/*.json")
            if not is_resource_group_manifest(json_file)
        ]
        cluster_builder = ClusterBuilder.from_json(json_paths, profile_path, zone_set)
    return cluster_builder
