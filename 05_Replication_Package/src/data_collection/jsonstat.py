"""Parse JSON-stat 2.0 dataset responses (as served by the Eurostat dissemination API).

A JSON-stat dataset is a flat array in row-major order over the dimensions listed in `id`, with
`size` giving the number of categories per dimension; the last dimension varies fastest.
Eurostat sends `value` and `status` as sparse objects keyed by flat position. Cells without a
value are omitted, and some omitted cells still carry a status flag (for example confidential).
Both kinds of cell are returned here so that missing and flagged observations stay identifiable.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass


class JsonStatError(ValueError):
    """Raised when a response is not a well-formed JSON-stat dataset."""


@dataclass(frozen=True)
class Dimension:
    id: str
    label: str
    codes: tuple[str, ...]
    labels: dict[str, str]


@dataclass(frozen=True)
class Observation:
    position: int
    coords: tuple[str, ...]
    value: float | int | None
    status: str | None


def _category_codes(dim_id: str, category: dict, size: int) -> tuple[str, ...]:
    index = category.get("index")
    if index is None:
        labels = category.get("label") or {}
        if size == 1 and len(labels) == 1:
            return (next(iter(labels)),)
        raise JsonStatError(f"Dimension {dim_id!r} has no category index")
    if isinstance(index, list):
        codes = list(index)
    elif isinstance(index, dict):
        codes = [None] * len(index)
        for code, position in index.items():
            if not isinstance(position, int) or not 0 <= position < len(index) or codes[position] is not None:
                raise JsonStatError(f"Dimension {dim_id!r} has an invalid category index")
            codes[position] = code
    else:
        raise JsonStatError(f"Dimension {dim_id!r} has an unsupported category index")
    if len(codes) != size:
        raise JsonStatError(f"Dimension {dim_id!r} lists {len(codes)} categories but size is {size}")
    return tuple(codes)


def _sparse(field, name: str, total: int) -> dict[int, object]:
    """Normalise a `value` or `status` field (object, array or absent) to {position: item}."""
    if field is None:
        return {}
    if isinstance(field, list):
        if len(field) != total:
            raise JsonStatError(f"Dense {name} array has {len(field)} cells; expected {total}")
        return {position: item for position, item in enumerate(field) if item is not None}
    if isinstance(field, dict):
        result = {}
        for key, item in field.items():
            try:
                position = int(key)
            except ValueError as exc:
                raise JsonStatError(f"Non-integer {name} position {key!r}") from exc
            if not 0 <= position < total:
                raise JsonStatError(f"{name} position {position} outside 0..{total - 1}")
            if item is not None:
                result[position] = item
        return result
    raise JsonStatError(f"Unsupported {name} field type: {type(field).__name__}")


class JsonStatDataset:
    def __init__(self, document: dict):
        if not isinstance(document, dict) or document.get("class") not in (None, "dataset"):
            raise JsonStatError("Not a JSON-stat dataset")
        if "error" in document:
            raise JsonStatError(f"Error response: {json.dumps(document['error'])[:300]}")
        try:
            ids, sizes, dims = document["id"], document["size"], document["dimension"]
        except KeyError as exc:
            raise JsonStatError(f"Missing JSON-stat field {exc}") from exc
        if len(ids) != len(sizes):
            raise JsonStatError("`id` and `size` have different lengths")

        dimensions = []
        for dim_id, size in zip(ids, sizes):
            if dim_id not in dims:
                raise JsonStatError(f"Dimension {dim_id!r} listed in `id` but not described")
            category = dims[dim_id].get("category", {})
            codes = _category_codes(dim_id, category, size)
            labels = {code: (category.get("label") or {}).get(code, code) for code in codes}
            dimensions.append(Dimension(dim_id, dims[dim_id].get("label", dim_id), codes, labels))

        self.label: str | None = document.get("label")
        self.updated: str | None = document.get("updated")
        self.dimensions: tuple[Dimension, ...] = tuple(dimensions)
        self.total_cells = math.prod(sizes)
        self._values = _sparse(document.get("value"), "value", self.total_cells)

        status = document.get("status")
        if isinstance(status, str):
            self._status = {position: status for position in self._values}
        else:
            self._status = _sparse(status, "status", self.total_cells)
        self.status_labels: dict[str, str] = dict(
            ((document.get("extension") or {}).get("status") or {}).get("label") or {}
        )

    @property
    def dimension_ids(self) -> tuple[str, ...]:
        return tuple(dim.id for dim in self.dimensions)

    @property
    def n_values(self) -> int:
        return len(self._values)

    @property
    def n_status_only(self) -> int:
        return sum(1 for position in self._status if position not in self._values)

    def coords(self, position: int) -> tuple[str, ...]:
        if not 0 <= position < self.total_cells:
            raise IndexError(position)
        coords = []
        for dim in reversed(self.dimensions):
            position, index = divmod(position, len(dim.codes))
            coords.append(dim.codes[index])
        return tuple(reversed(coords))

    def observations(self) -> Iterator[Observation]:
        """Yield every cell with a value or a status flag, in flat-position order."""
        for position in sorted(self._values.keys() | self._status.keys()):
            status = self._status.get(position)
            yield Observation(position, self.coords(position), self._values.get(position), str(status) if status is not None else None)


def parse(raw: bytes) -> JsonStatDataset:
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise JsonStatError(f"Invalid JSON: {exc}") from exc
    return JsonStatDataset(document)
