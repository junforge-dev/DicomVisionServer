"""Catch up a viewer after a registration committed but its response was lost."""
import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from uuid import uuid4

from fastapi import HTTPException


_UUID = r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}"


@dataclass(frozen=True)
class UploadViewGroup:
    """One open tab. These hints may only add protection; never establish ownership."""

    series_ids: frozenset[str]
    view_ids: frozenset[str]
    has_local_edits: bool

    @classmethod
    def parse_list(cls, value: str | None) -> tuple["UploadViewGroup", ...]:
        if value is None:
            return ()
        try:
            if len(value.encode("utf-8")) > 131072:
                raise ValueError
            groups = json.loads(value)
            if not isinstance(groups, list) or len(groups) > 128:
                raise ValueError
            result = []
            count = 0
            for group in groups:
                if not isinstance(group, dict) or group.keys() != {"seriesIds", "viewIds", "hasLocalEdits"}:
                    raise ValueError
                series, views, local = group["seriesIds"], group["viewIds"], group["hasLocalEdits"]
                if not isinstance(series, list) or not series or not isinstance(views, list) or not isinstance(local, bool):
                    raise ValueError
                count += len(series) + len(views)
                if count > 2048 or any(not isinstance(s, str) or not re.fullmatch(
                    _UUID + r"(?:::phase::[0-9]{1,10})?", s
                ) for s in series) or any(not isinstance(v, str) or not re.fullmatch(_UUID, v) for v in views):
                    raise ValueError
                result.append(cls(frozenset(series), frozenset(views), local))
            return tuple(result)
        except (ValueError, RecursionError):
            raise HTTPException(422, "Invalid upload view groups.") from None


@dataclass(frozen=True)
class RegistrationRequest:
    viewer: str
    sequence: int
    revision: str
    retained_series_ids: frozenset[str] = frozenset()
    upload_view_groups: tuple[UploadViewGroup, ...] = ()

    @classmethod
    def parse(cls, header: str | None, *, retained_series_ids: str | None = None,
              upload_view_groups: str | None = None):
        groups = UploadViewGroup.parse_list(upload_view_groups)
        retained = frozenset()
        if retained_series_ids is not None:
            try:
                if len(retained_series_ids.encode("utf-8")) > 65536:
                    raise ValueError
                entries = json.loads(retained_series_ids)
                if not isinstance(entries, list) or len(entries) > 1024 or any(
                    not isinstance(entry, str)
                    or not re.fullmatch(_UUID, entry)
                    for entry in entries
                ):
                    raise ValueError
                retained = frozenset(entries)
            except (ValueError, RecursionError):
                raise HTTPException(422, "Invalid retained series list.") from None
        if header is None:
            if groups:
                raise HTTPException(409, "Protecting open views requires a registration cursor.")
            if retained:
                raise HTTPException(409, "Retaining series requires a confirmed registration.")
            return None
        match = re.fullmatch(r"([A-Za-z0-9-]{1,64}):([1-9][0-9]{0,15}):(0|[a-f0-9]{32}\.[1-9][0-9]{0,15})", header)
        if not match:
            raise HTTPException(400, "Invalid registration cursor.")
        viewer, sequence, revision = match.groups()
        return cls(viewer, int(sequence), revision, retained, groups)


class RegistrationHistory:
    """One workspace, accessed under the publication lock. Never retain old images or summaries."""

    def __init__(self) -> None:
        self._epoch = uuid4().hex
        self._revision = 0
        self._display: dict[str, int] = {}
        self._masks: dict[str, int] = {}
        self._requests: OrderedDict[str, tuple[int, int]] = OrderedDict()

    def check_order(self, request: RegistrationRequest | None) -> None:
        if request and request.sequence <= self._requests.get(request.viewer, (0, 0))[0]:
            raise HTTPException(409, "A newer registration has already completed.")
        if request and request.retained_series_ids:
            since = self._applied_revision(request)
            if request.revision == "0" or since < 0 or any(
                (since < self._revision and sid not in self._display)
                or max(self._display.get(sid, 0), self._masks.get(sid, 0)) > since
                for sid in request.retained_series_ids
            ):
                raise HTTPException(409, "The retained selection changed. Refresh before uploading.")

    def _applied_revision(self, request: RegistrationRequest) -> int:
        if request.revision == "0":
            # A first request can itself be lost, e.g. after opening a series via PACS.
            return self._requests.get(request.viewer, (0, self._revision))[1]
        epoch, revision = request.revision.split(".")
        return int(revision) if epoch == self._epoch and int(revision) <= self._revision else -1

    def publish(
        self,
        request: RegistrationRequest | None,
        active: set[str],
        changed: set[str],
        retired_masks: set[str],
    ) -> tuple[str | None, set[str] | None, set[str]]:
        # Read the previous version stamps before folding in the current operation.
        # Absent IDs are recovered from the live set, so removals need no tombstones.
        missed_changes = None
        missed_masks: set[str] = set()
        if request:
            since = self._applied_revision(request)
            if since != self._revision:
                missed_changes = {sid for sid, stamp in self._display.items() if stamp > since and sid in active}
                missed_masks = {sid for sid, stamp in self._masks.items() if stamp > since and sid in active}
            self._requests[request.viewer] = (request.sequence, since)
            self._requests.move_to_end(request.viewer)
            if len(self._requests) > 16:
                self._requests.popitem(last=False)

        self._revision += 1
        # A newly allocated ID cannot replace an open view. Other entry points can
        # add and open such a series between two acknowledgements.
        self._display = {sid: self._revision if sid in changed else self._display.get(sid, 0) for sid in active}
        self._masks = {sid: self._revision if sid in retired_masks else self._masks.get(sid, 0) for sid in active}
        return (f"{self._epoch}.{self._revision}" if request else None), missed_changes, missed_masks
