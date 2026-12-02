"""Registry linking variable resource technology names to their resource data.

A variable resource has an optional ``existing`` side, matched against the
``technology`` column of the generators table, and an optional ``new_build``
side, matched against the technology and detail parts of a new-build settings
name (``<technology>_<detail>_<cost_case>``). The packaged defaults live in
``powergenome/data/variable_resources.yml``; the ``variable_resources`` setting
adds resources or replaces them by key, inline or from registry files.
"""

import copy
import functools
import itertools
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import yaml

DEFAULT_REGISTRY_PATH = Path(__file__).parent / "data" / "variable_resources.yml"

SIDES = ("existing", "new_build")
EXISTING_KEYS = {"technology", "resource_group", "profiles"}
NEW_BUILD_KEYS = {
    "technology",
    "detail",
    "resource_group",
    "cluster_keys",
    "supply_curve",
    "profiles",
}


class VariableResourceError(ValueError):
    """The variable resource registry is invalid."""


def _normalize(x: Optional[str]) -> Optional[str]:
    """
    Normalize string to lowercase, no whitespace, and no underscores.

    Examples
    --------
    >>> _normalize('Offshore Wind')
    'offshorewind'
    >>> _normalize('OffshoreWind')
    'offshorewind'
    >>> _normalize('Offshore_Wind')
    'offshorewind'
    >>> _normalize(None) is None
    True
    """
    if not x:
        return x
    return re.sub(r"\s+|_", "", str(x).lower())


def split_new_build_name(
    name: str,
) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Split a new-build technology name into technology, detail and cost case.

    New-build names join the three parts with underscores, as the cost lookup
    does, so the parts are read by position. Missing parts are `None`.

    Examples
    --------
    >>> split_new_build_name('UtilityPV_Class1_Moderate')
    ('UtilityPV', 'Class1', 'Moderate')
    >>> split_new_build_name('UtilityPV_Class1')
    ('UtilityPV', 'Class1', None)
    >>> split_new_build_name('UtilityPV')
    ('UtilityPV', None, None)
    """
    parts = str(name).split("_")
    padded = parts + [None] * (3 - len(parts))
    return padded[0], padded[1], padded[2]


def _as_names(value: Any, resource: str, side: str, key: str) -> Tuple[str, ...]:
    """Return a one-name-or-list value as a tuple of non-empty strings."""
    names = value if isinstance(value, (list, tuple)) else [value]
    if not names:
        raise VariableResourceError(
            f"Variable resource '{resource}' {side} '{key}' is empty"
        )
    for name in names:
        if not isinstance(name, (str, int)) or isinstance(name, bool) or name == "":
            raise VariableResourceError(
                f"Variable resource '{resource}' {side} '{key}' must be a name or "
                f"a list of names, got {value!r}"
            )
    normalized = [_normalize(str(n)) for n in names]
    repeated = sorted({n for n in normalized if normalized.count(n) > 1})
    if repeated:
        raise VariableResourceError(
            f"Variable resource '{resource}' {side} '{key}' repeats {repeated}"
        )
    return tuple(str(n) for n in names)


def _resource_group(value: Any, resource: str, side: str) -> Dict[str, Any]:
    if not isinstance(value, Mapping) or not value:
        raise VariableResourceError(
            f"Variable resource '{resource}' {side} 'resource_group' must be a "
            f"non-empty mapping, got {value!r}"
        )
    if "existing" in value:
        raise VariableResourceError(
            f"Variable resource '{resource}' {side} 'resource_group' cannot set "
            "'existing'; it is set by the side"
        )
    return dict(value)


@dataclass(frozen=True)
class ExistingEntry:
    """
    One ``existing`` entry of a variable resource.

    An entry has either `profiles`, a tidy profile file with one profile per
    region, or the deprecated `resource_group` keys that select a JSON
    resource group.
    """

    resource: str
    technology: Tuple[str, ...]
    resource_group: Optional[Dict[str, Any]] = field(default=None, hash=False)
    profiles: Optional[str] = None
    base_dir: Optional[Path] = None


@dataclass(frozen=True)
class NewBuildEntry:
    """
    One ``new_build`` entry of a variable resource.

    An entry has either a `supply_curve` table and a `profiles` file, or the
    deprecated `resource_group` keys that select a JSON resource group.
    """

    resource: str
    technology: Tuple[str, ...]
    detail: Optional[Tuple[str, ...]]
    resource_group: Optional[Dict[str, Any]] = field(default=None, hash=False)
    supply_curve: Optional[str] = None
    profiles: Optional[str] = None
    base_dir: Optional[Path] = None
    explicit_cluster_keys: Optional[Dict[str, Any]] = field(default=None, hash=False)

    @property
    def cluster_keys(self) -> Dict[str, Any]:
        """
        Keys a `renewables_clusters` entry must repeat to use this entry.

        These are the `resource_group` keys, the `cluster_keys` of a supply
        curve entry, or `{technology: <resource key>}`.
        """
        if self.resource_group is not None:
            return dict(self.resource_group)
        if self.explicit_cluster_keys is not None:
            return dict(self.explicit_cluster_keys)
        return {"technology": self.resource}

    def matches(self, tech: str, detail: Optional[str]) -> bool:
        """Whether normalized `tech` and `detail` match this entry."""
        if tech not in {_normalize(t) for t in self.technology}:
            return False
        return self.detail is None or detail in {_normalize(d) for d in self.detail}


def _side_entries(value: Any, resource: str, side: str) -> List[Mapping]:
    entries = value if isinstance(value, list) else [value]
    if not entries:
        raise VariableResourceError(f"Variable resource '{resource}' {side} is empty")
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise VariableResourceError(
                f"Variable resource '{resource}' {side} entries must be mappings, "
                f"got {entry!r}"
            )
    return entries


def _check_keys(entry: Mapping, allowed: set, resource: str, side: str) -> None:
    unknown = sorted(set(entry) - allowed)
    if unknown:
        raise VariableResourceError(
            f"Variable resource '{resource}' {side} has unknown keys {unknown}; "
            f"allowed keys are {sorted(allowed)}"
        )
    if "technology" not in entry:
        raise VariableResourceError(
            f"Variable resource '{resource}' {side} entry is missing 'technology'"
        )
    if side == "existing":
        sources = [k for k in ("profiles", "resource_group") if k in entry]
        if len(sources) != 1:
            raise VariableResourceError(
                f"Variable resource '{resource}' existing entry needs exactly one of "
                f"'profiles' or 'resource_group', got {sources or 'neither'}"
            )
        if "profiles" in entry and (
            not isinstance(entry["profiles"], (str, os.PathLike))
            or not str(entry["profiles"])
        ):
            raise VariableResourceError(
                f"Variable resource '{resource}' existing 'profiles' must be a file "
                f"name, got {entry['profiles']!r}"
            )
    else:
        has_files = [k for k in ("supply_curve", "profiles") if k in entry]
        if "resource_group" in entry:
            extra = has_files + (["cluster_keys"] if "cluster_keys" in entry else [])
            if extra:
                raise VariableResourceError(
                    f"Variable resource '{resource}' new_build entry has "
                    f"'resource_group' and {extra}; use either 'resource_group' or "
                    "'supply_curve' with 'profiles'"
                )
        elif len(has_files) != 2:
            raise VariableResourceError(
                f"Variable resource '{resource}' new_build entry needs "
                "'supply_curve' and 'profiles' (or the deprecated 'resource_group')"
            )
        cluster_keys = entry.get("cluster_keys")
        if cluster_keys is not None and (
            not isinstance(cluster_keys, Mapping) or "technology" not in cluster_keys
        ):
            raise VariableResourceError(
                f"Variable resource '{resource}' new_build 'cluster_keys' must be a "
                f"mapping that includes 'technology', got {cluster_keys!r}"
            )
        for key in has_files:
            if not isinstance(entry[key], (str, os.PathLike)) or not str(entry[key]):
                raise VariableResourceError(
                    f"Variable resource '{resource}' new_build '{key}' must be a "
                    f"file name, got {entry[key]!r}"
                )


class VariableResourceRegistry:
    """
    Variable resources keyed by name, with technology matching.

    Parameters
    ----------
    resources
        Mapping of resource key to a definition with optional `existing` and
        `new_build` sides. Each side is one entry or a list of entries.
    base_dirs
        Folder of the registry file each resource came from, by resource key.
        Relative `profiles` names are looked up there first.

    Raises
    ------
    VariableResourceError
        A definition is malformed, one existing technology name is claimed
        twice, or two new-build entries tie for a match.

    Examples
    --------
    >>> registry = VariableResourceRegistry({
    ...     'offshorewind': {
    ...         'existing': {
    ...             'technology': 'Offshore Wind Turbine',
    ...             'resource_group': {'technology': 'offshorewind'},
    ...         },
    ...         'new_build': [
    ...             {'technology': 'OffShoreWind',
    ...              'resource_group': {'technology': 'offshorewind'}},
    ...             {'technology': 'OffShoreWind', 'detail': ['OTRG1', 'OTRG2'],
    ...              'resource_group': {'technology': 'offshorewind',
    ...                                 'turbine_type': 'fixed'}},
    ...         ],
    ...     },
    ... })
    >>> registry.match_existing('offshore_wind_turbine').resource
    'offshorewind'
    >>> registry.match_new_build('OffShoreWind', 'OTRG2').resource_group
    {'technology': 'offshorewind', 'turbine_type': 'fixed'}
    >>> registry.match_new_build('OffShoreWind', 'OTRG9').resource_group
    {'technology': 'offshorewind'}
    >>> registry.match_new_build('Unknown') is None
    True
    """

    def __init__(
        self,
        resources: Mapping[str, Any],
        base_dirs: Optional[Mapping[str, Optional[Path]]] = None,
    ) -> None:
        self.base_dirs = dict(base_dirs or {})
        if not isinstance(resources, Mapping):
            raise VariableResourceError(
                f"Variable resources must be a mapping of resource keys, got "
                f"{type(resources).__name__}"
            )
        self.resources = {str(k): copy.deepcopy(v) for k, v in resources.items()}
        self.existing: List[ExistingEntry] = []
        self.new_build: List[NewBuildEntry] = []
        for resource, definition in self.resources.items():
            self._add_resource(resource, definition)
        self._existing_index = self._index_existing()
        self._check_new_build_ties()

    def _add_resource(self, resource: str, definition: Any) -> None:
        if not isinstance(definition, Mapping):
            raise VariableResourceError(
                f"Variable resource '{resource}' must be a mapping with "
                f"'existing' and/or 'new_build', got {definition!r}"
            )
        unknown = sorted(set(definition) - set(SIDES))
        if unknown:
            raise VariableResourceError(
                f"Variable resource '{resource}' has unknown keys {unknown}; "
                f"allowed keys are {list(SIDES)}"
            )
        if not any(definition.get(side) for side in SIDES):
            raise VariableResourceError(
                f"Variable resource '{resource}' needs an 'existing' or "
                "'new_build' side"
            )
        if definition.get("existing"):
            for entry in _side_entries(definition["existing"], resource, "existing"):
                _check_keys(entry, EXISTING_KEYS, resource, "existing")
                self.existing.append(
                    ExistingEntry(
                        resource=resource,
                        technology=_as_names(
                            entry["technology"], resource, "existing", "technology"
                        ),
                        resource_group=(
                            _resource_group(
                                entry["resource_group"], resource, "existing"
                            )
                            if "resource_group" in entry
                            else None
                        ),
                        profiles=(
                            str(entry["profiles"]) if "profiles" in entry else None
                        ),
                        base_dir=self.base_dirs.get(resource),
                    )
                )
        if definition.get("new_build"):
            for entry in _side_entries(definition["new_build"], resource, "new_build"):
                _check_keys(entry, NEW_BUILD_KEYS, resource, "new_build")
                detail = entry.get("detail")
                self.new_build.append(
                    NewBuildEntry(
                        resource=resource,
                        technology=_as_names(
                            entry["technology"], resource, "new_build", "technology"
                        ),
                        detail=(
                            None
                            if detail is None
                            else _as_names(detail, resource, "new_build", "detail")
                        ),
                        resource_group=(
                            _resource_group(
                                entry["resource_group"], resource, "new_build"
                            )
                            if "resource_group" in entry
                            else None
                        ),
                        supply_curve=(
                            str(entry["supply_curve"])
                            if "supply_curve" in entry
                            else None
                        ),
                        profiles=(
                            str(entry["profiles"]) if "profiles" in entry else None
                        ),
                        base_dir=self.base_dirs.get(resource),
                        explicit_cluster_keys=(
                            _resource_group(
                                entry["cluster_keys"], resource, "new_build"
                            )
                            if "cluster_keys" in entry
                            else None
                        ),
                    )
                )

    def _index_existing(self) -> Dict[str, ExistingEntry]:
        index: Dict[str, ExistingEntry] = {}
        for entry in self.existing:
            for name in entry.technology:
                key = _normalize(name)
                if key in index:
                    other = index[key]
                    where = (
                        f"twice in resource '{entry.resource}'"
                        if other.resource == entry.resource
                        else f"by resources '{other.resource}' and '{entry.resource}'"
                    )
                    raise VariableResourceError(
                        f"Existing technology '{name}' is claimed {where}"
                    )
                index[key] = entry
        return index

    def _check_new_build_ties(self) -> None:
        for a, b in itertools.combinations(self.new_build, 2):
            shared = {_normalize(t) for t in a.technology} & {
                _normalize(t) for t in b.technology
            }
            if not shared:
                continue
            if a.detail is None and b.detail is None:
                overlap = None
            elif a.detail is None or b.detail is None:
                continue
            else:
                overlap = sorted(
                    {_normalize(d) for d in a.detail}
                    & {_normalize(d) for d in b.detail}
                )
                if not overlap:
                    continue
            where = (
                f"in resource '{a.resource}'"
                if a.resource == b.resource
                else f"in resources '{a.resource}' and '{b.resource}'"
            )
            details = f" and detail {overlap}" if overlap else " with no detail"
            raise VariableResourceError(
                f"Two new-build entries {where} both match technology "
                f"{sorted(shared)}{details}"
            )

    def match_existing(self, tech: Optional[str]) -> Optional[ExistingEntry]:
        """Return the existing entry claiming generator technology `tech`."""
        return self._existing_index.get(_normalize(tech))

    def match_new_build(
        self, tech: Optional[str], detail: Optional[str] = None
    ) -> Optional[NewBuildEntry]:
        """
        Return the new-build entry matching `tech` and `detail`.

        An entry that names the detail wins over one that matches every detail.
        """
        tech = _normalize(tech)
        detail = _normalize(detail)
        matches = [e for e in self.new_build if e.matches(tech, detail)]
        if not matches:
            return None
        # Load-time checks leave at most one match of each kind.
        specific = [e for e in matches if e.detail is not None]
        return (specific or matches)[0]


@functools.lru_cache(maxsize=None)
def _read_registry_file(path: str, mtime: float = None) -> Dict[str, Any]:
    try:
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
    except FileNotFoundError as exc:
        raise VariableResourceError(
            f"Variable resource file {path} does not exist"
        ) from exc
    if (
        isinstance(data, Mapping)
        and set(data) == {"variable_resources"}
        and isinstance(data["variable_resources"], Mapping)
    ):
        # Accept a file written as a settings fragment.
        data = data["variable_resources"]
    if not isinstance(data, Mapping):
        raise VariableResourceError(
            f"Variable resource file {path} must hold a mapping of resource keys"
        )
    return data


def read_registry_file(path: Union[str, os.PathLike]) -> Dict[str, Any]:
    """Return a copy of the resources in a registry YAML file."""
    path = Path(path).expanduser()
    mtime = path.stat().st_mtime if path.exists() else None
    return copy.deepcopy(_read_registry_file(str(path), mtime))


def default_resources() -> Dict[str, Any]:
    """Return a copy of the packaged default variable resources."""
    return read_registry_file(DEFAULT_REGISTRY_PATH)


def merge_resources(
    defaults: Mapping[str, Any], overrides: Optional[Mapping[str, Any]]
) -> Dict[str, Any]:
    """
    Merge `overrides` into `defaults` by resource key.

    A resource in `overrides` replaces the default with the same key whole. A
    resource set to `None` removes the default.

    Examples
    --------
    >>> merge_resources({'a': 1, 'b': 2}, {'b': 3, 'c': 4})
    {'a': 1, 'b': 3, 'c': 4}
    >>> merge_resources({'a': 1, 'b': 2}, {'a': None})
    {'b': 2}
    """
    merged = copy.deepcopy(dict(defaults))
    if overrides is None:
        return merged
    if not isinstance(overrides, Mapping):
        raise VariableResourceError(
            "The 'variable_resources' setting must be a mapping of resource keys, "
            f"got {type(overrides).__name__}"
        )
    for key, value in overrides.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def registry_files(settings: Optional[Mapping]) -> List[Path]:
    """Return the registry files named in the `variable_resources` setting."""
    value = (settings or {}).get("variable_resources")
    items = value if isinstance(value, list) else [value]
    return [Path(item).expanduser() for item in items if isinstance(item, (str, Path))]


def _resource_layers(
    settings: Optional[Mapping],
) -> List[Tuple[Mapping[str, Any], Optional[Path]]]:
    """Return (resources, folder) layers from `variable_resources`, in order."""
    value = (settings or {}).get("variable_resources")
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    layers = []
    for item in items:
        if isinstance(item, (str, os.PathLike)):
            path = Path(item).expanduser()
            layers.append((read_registry_file(path), path.parent))
        elif isinstance(item, Mapping) or item is None:
            layers.append((item or {}, None))
        else:
            raise VariableResourceError(
                "The 'variable_resources' setting must be a mapping of resource "
                "keys, a registry file path, or a list of these, got "
                f"{type(item).__name__}"
            )
    return layers


def get_registry(settings: Optional[Mapping] = None) -> VariableResourceRegistry:
    """
    Build the registry from the packaged defaults and `variable_resources`.

    Parameters
    ----------
    settings
        Settings with an optional `variable_resources` value: a mapping of
        resources, the path of a registry YAML file, or a list of these merged
        in order. If `None`, only the defaults are used.
    """
    resources = default_resources()
    base_dirs: Dict[str, Optional[Path]] = {}
    for layer, folder in _resource_layers(settings):
        resources = merge_resources(resources, layer)
        for key, value in layer.items():
            base_dirs[key] = folder if value is not None else None
    return VariableResourceRegistry(resources, base_dirs)


@functools.lru_cache(maxsize=1)
def default_registry() -> VariableResourceRegistry:
    """Return the registry built from the packaged defaults only."""
    return get_registry(None)


def _as_list(value: Any) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def resolve_data_path(
    name: Union[str, os.PathLike],
    resource: str,
    base_dir: Optional[Path] = None,
    settings: Optional[Mapping] = None,
) -> Path:
    """
    Find a data file named by a registry entry.

    A relative name is looked up in the folder of the registry file the entry
    came from (`base_dir`), then in each `RESOURCE_GROUP_PROFILES` folder from
    the settings, then in the `RESOURCE_GROUP_PROFILES` environment setting.

    Raises
    ------
    FileNotFoundError
        The file is not in any of these places.
    """
    from powergenome.params import SETTINGS

    path = Path(name).expanduser()
    if path.is_absolute():
        candidates = [path]
    else:
        roots = []
        if base_dir is not None:
            roots.append(base_dir)
        roots.extend(_as_list((settings or {}).get("RESOURCE_GROUP_PROFILES")))
        roots.extend(_as_list(SETTINGS.get("RESOURCE_GROUP_PROFILES")))
        candidates = [Path(root).expanduser() / path for root in roots]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(c) for c in candidates) or "no folders"
    raise FileNotFoundError(
        f"File '{name}' for variable resource '{resource}' was not found "
        f"(searched {searched}). Set RESOURCE_GROUP_PROFILES or give an absolute "
        "path."
    )


def resolve_profile_path(
    entry: ExistingEntry, settings: Optional[Mapping] = None
) -> Path:
    """Find the profile file named by an existing entry (see `resolve_data_path`)."""
    return resolve_data_path(entry.profiles, entry.resource, entry.base_dir, settings)


def missing_data_files(
    registry: VariableResourceRegistry, settings: Optional[Mapping] = None
) -> List[str]:
    """Return a message for each registry data file that cannot be found."""
    messages = []
    for entry in registry.existing + registry.new_build:
        for name in (
            getattr(entry, "profiles", None),
            getattr(entry, "supply_curve", None),
        ):
            if name is None:
                continue
            try:
                resolve_data_path(name, entry.resource, entry.base_dir, settings)
            except FileNotFoundError as exc:
                messages.append(str(exc))
    return list(dict.fromkeys(messages))
