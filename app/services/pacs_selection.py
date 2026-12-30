"""Bind one PACS query or retrieval to the requested study before publication."""
from __future__ import annotations

from collections.abc import Iterable
from unicodedata import normalize

from isotome_core.errors import IsotomeValueError
from isotome_core.patient_identity import PatientEvidence, patient_id_scope
from isotome_pacs.client import PacsError, query_patient, uid
from pydicom.dataset import Dataset
from pydicom.valuerep import PersonName

from app.core.patient_identity import is_linkable_patient_id
from app.models.viewer import SeriesRecord
from app.schemas.pacs import PacsPatientSelection, PacsSeriesItem, PacsSeriesSelection, PacsStudyItem


class PacsSelectionError(ValueError):
    status_code = None

    def __init__(self):
        super().__init__("PACS response does not match the selected study, patient or instances.")


def _name_key(form: str) -> str:
    return " ".join(normalize("NFC", form).replace("^", " ").split()).casefold()


def _name_forms(value: str) -> set[str]:
    # PN can contain alphabetic, ideographic and phonetic representations.
    return {key for form in value.split("=") if (key := _name_key(form))}


def _uid(value: str | None) -> str:
    try:
        return uid(value or "")
    except PacsError:
        raise PacsSelectionError from None


def _json_uid(row: dict, tag: str) -> str | None:
    if tag not in row:
        return None
    item = row[tag]
    values = item.get("Value") if isinstance(item, dict) else None
    if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], str):
        raise PacsSelectionError
    return _uid(values[0])


def checked_query_uids(row: dict, study: str | None = None) -> None:
    """QIDO parsers normally take only the first value. Identifiers are single-valued."""
    actual = _json_uid(row, "0020000D")
    if study is None:
        _uid(actual)
    elif actual not in (None, study) or not _json_uid(row, "0020000E"):
        raise PacsSelectionError


def _scope_fields(scope) -> dict[str, list[str]]:
    if scope is None:
        raise PacsSelectionError
    return {key: [value] if isinstance(value, str) else list(value) for key, value in scope}


def patient_fields(row: dict | Dataset) -> dict:
    """Internal comparison fields. Query output goes through query_item below."""
    if isinstance(row, Dataset):
        patient, issuer = row.get("PatientID") or "", row.get("IssuerOfPatientID") or ""
        if not isinstance(patient, str) or not isinstance(issuer, str):
            raise PacsSelectionError
        name = row.get("PatientName") or ""
        if not isinstance(name, (str, PersonName)):
            raise PacsSelectionError
        name = str(name).strip()
        if "\\" in name or name.count("=") > 2:
            raise PacsSelectionError
        return dict(patientId=patient.strip() or None, patientIdIssuer=issuer.strip() or None,
                    patientName=name or None,
                    patientIdScope=_scope_fields(patient_id_scope(row)) or None)
    try:
        fields = query_patient(row)
    except (PacsError, TypeError, AttributeError, KeyError, IndexError):
        raise PacsSelectionError from None
    if "patientIdScope" in fields:
        fields["patientIdScope"] = _scope_fields(fields["patientIdScope"])
    fields["patientName"] = fields.pop("patientNameForms", None)
    return fields


class PacsSelection:
    """Accumulate populated fields. Missing values never erase prior evidence."""

    def __init__(self, selected: PacsPatientSelection | None = None):
        self.expected_count = selected.expected_instance_count if isinstance(selected, PacsSeriesSelection) else None
        self._owner = PatientEvidence()
        self._name_without_id = False
        self._common_names: set[str] | None = None
        self._labels: dict[str, str] = {}
        self.identity = PacsPatientSelection()
        if selected is not None:
            self.add(selected)

    def add(self, item: PacsPatientSelection) -> None:
        patient_id, issuer = (item.patient_id or "").strip(), (item.patient_id_issuer or "").strip()
        scope = item.patient_id_scope or {}
        sizes = {"TypeOfPatientID": 1, "UniversalEntityID": 2, "IdentifierTypeCode": 1,
                 "AssigningJurisdictionCodeSequence": 3, "AssigningAgencyOrDepartmentCodeSequence": 3}
        for key, parts in scope.items():
            if len(parts) != sizes.get(key) or not parts[-1].strip():
                raise PacsSelectionError
            if key == "UniversalEntityID" and not parts[0].strip():
                raise PacsSelectionError
        try:
            self._owner.add(patient_id, issuer, tuple((k, tuple(v)) for k, v in scope.items()), "")
        except IsotomeValueError:
            raise PacsSelectionError from None
        name = (item.patient_name or "").strip()
        current = self.identity
        forms = _name_forms(name)
        if forms:
            # Keep the actual identifier for retrieval, but a common placeholder
            # cannot authorise conflicting names in the selected study.
            self._name_without_id |= not is_linkable_patient_id(patient_id)
            # Two records may each match a different representation of the
            # first PN without identifying a common patient across the batch.
            self._common_names = forms if self._common_names is None else self._common_names & forms
            # Remember only labels already visible in a query row or selection.
            # At most three distinct forms can intersect the first PN.
            label = next(part.strip() for part in name.split("=") if _name_key(part))
            if (key := _name_key(label)) in self._common_names:
                self._labels.setdefault(key, label)
            if self._name_without_id and current.patient_name:
                if not self._common_names:
                    raise PacsSelectionError
                # A follow-up series query or download may only use forms
                # that all preceding records with names had in common.
                current.patient_name = "=".join(
                    part for part in current.patient_name.split("=") if _name_forms(part) & self._common_names
                )
            current.patient_name = current.patient_name or name
        current.patient_id = current.patient_id or patient_id or None
        current.patient_id_issuer = current.patient_id_issuer or issuer or None
        current.patient_id_scope = {**(current.patient_id_scope or {}), **scope} or None

    def query_item[T: PacsStudyItem | PacsSeriesItem](self, item: T) -> T:
        fields = self.identity.model_dump()
        if self._name_without_id and self._common_names is not None:
            # A follow-up request must be able to return the actual common name
            # without disclosing an unseen alternate spelling to the client.
            label = next((value for key, value in self._labels.items() if key in self._common_names), None)
            if label is None:
                raise PacsSelectionError
        else:
            label = next(iter(self._labels.values()), None)
        fields["patient_name"] = label
        if sum(bool(_name_key(part)) for part in (item.patient_name or "").split("=")) > 1:
            # Omit the optional raw attribute instead of rewriting its value.
            fields["raw"] = {k: v for k, v in item.raw.items() if k not in {"00100010", "PatientName"}}
        return item.model_copy(update=fields)

    def check_json(self, row: dict, study: str, series: str, sop: str | None = None) -> str | None:
        if (_json_uid(row, "0020000D") not in (None, study)
                or _json_uid(row, "0020000E") not in (None, series)):
            raise PacsSelectionError
        actual = _json_uid(row, "00080018")
        if sop is not None and actual not in (sop, None):
            raise PacsSelectionError
        self.add(PacsPatientSelection(**patient_fields(row)))
        return actual

    def check_header(self, dataset: Dataset) -> None:
        """Check each incoming PN before publishing any part of the batch."""
        self.add(PacsPatientSelection(**patient_fields(dataset)))

    def check_instances(self, rows: list[dict], study: str, series: str) -> list[str]:
        instances = [_uid(self.check_json(row, study, series)) for row in rows]
        if len(set(instances)) != len(instances):
            raise PacsSelectionError
        return instances

    def check_batch(self, records: Iterable[SeriesRecord], study: str, series: str,
                    count: int, expected_sops: list[str] | None = None) -> None:
        """Validate the exact headers the registry is about to publish."""
        if self.expected_count is not None and count != self.expected_count:
            raise PacsSelectionError
        received = set()
        for record in records:
            if record.study_instance_uid != study or record.series_instance_uid != series:
                raise PacsSelectionError
            fields = _scope_fields(record.patient_id_scope)
            for instance in record.instances:
                sop = _uid(instance.sop_instance_uid)
                if sop in received or instance.media_storage_sop_instance_uid != sop:
                    raise PacsSelectionError
                received.add(sop)
                self.add(PacsPatientSelection(
                    patientId=record.patient_id, patientIdIssuer=record.patient_id_issuer,
                    patientIdScope=fields,
                    patientName=instance.name_without_patient_id or instance.name_with_patient_id or record.patient_name,
                ))
        if not count or len(received) != count or (expected_sops is not None and received != set(expected_sops)):
            raise PacsSelectionError


def checked_studies(items: list[PacsStudyItem]) -> list[PacsStudyItem]:
    studies: dict[str, PacsSelection] = {}
    for item in items:
        study = _uid(item.study_instance_uid)
        if study not in studies:
            studies[study] = PacsSelection()
        studies[study].add(item)
    return [studies[item.study_instance_uid].query_item(item) for item in items]


def checked_series(items: list[PacsSeriesItem], selected) -> list[PacsSeriesItem]:
    patient = PacsSelection(selected)
    for item in items:
        if item.study_instance_uid != selected.study_instance_uid:
            raise PacsSelectionError
        _uid(item.series_instance_uid)
        patient.add(item)
    return [patient.query_item(item) for item in items]
