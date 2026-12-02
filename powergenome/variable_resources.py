"""Registry linking variable resource technology names to their resource data.

A variable resource has an optional ``existing`` side, matched against the
``technology`` column of the generators table, and an optional ``new_build``
side, matched against the technology and detail parts of a new-build settings
name (``<technology>_<detail>_<cost_case>``). The packaged defaults live in
``powergenome/data/variable_resources.yml``; the ``variable_resources`` setting
adds resources or replaces them by key.
"""

import copy
import functools
import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

DEFAULT_REGISTRY_PATH = Path(__file__).parent / "data" / "variable_resources.yml"

SIDES = ("existing", "new_build")
EXISTING_KEYS = {"technology", "resource_group"}
NEW_BUILD_KEYS = {"technology", "detail", "resource_group"}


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
    """One ``existing`` entry of a variable resource."""

    resource: str
    technology: Tuple[str, ...]
    resource_group: Dict[str, Any] = field(hash=False)


@dataclass(frozen=True)
class NewBuildEntry:
    """One ``new_build`` entry of a variable resource."""

    resource: str
    technology: Tuple[str, ...]
    detail: Optional[Tuple[str, ...]]
    resource_group: Dict[str, Any] = field(hash=False)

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
    if "resource_group" not in entry:
        raise VariableResourceError(
            f"Variable resource '{resource}' {side} entry is missing 'resource_group'"
        )


class VariableResourceRegistry:
    """
    Variable resources keyed by name, with technology matching.

    Parameters
    ----------
    resources
        Mapping of resource key to a definition with optional `existing` and
        `new_build` sides. Each side is one entry or a list of entries.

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

    def __init__(self, resources: Mapping[str, Any]) -> None:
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
                        resource_group=_resource_group(
                            entry["resource_group"], resource, "existing"
                        ),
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
                        resource_group=_resource_group(
                            entry["resource_group"], resource, "new_build"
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
def _read_registry_file(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, Mapping):
        raise VariableResourceError(
            f"Variable resource file {path} must hold a mapping of resource keys"
        )
    return data


def default_resources() -> Dict[str, Any]:
    """Return a copy of the packaged default variable resources."""
    return copy.deepcopy(_read_registry_file(str(DEFAULT_REGISTRY_PATH)))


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


def get_registry(settings: Optional[Mapping] = None) -> VariableResourceRegistry:
    """
    Build the registry from the packaged defaults and `variable_resources`.

    Parameters
    ----------
    settings
        Settings with an optional `variable_resources` mapping. If `None`, only
        the defaults are used.
    """
    overrides = (settings or {}).get("variable_resources")
    return VariableResourceRegistry(merge_resources(default_resources(), overrides))


@functools.lru_cache(maxsize=1)
def default_registry() -> VariableResourceRegistry:
    """Return the registry built from the packaged defaults only."""
    return get_registry(None)
