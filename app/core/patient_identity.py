"""Private DICOM patient identity shared by registration and reference checks."""

from typing import NamedTuple

from isotome_core.patient_identity import (
    PatientScope as PatientScope,
    can_link_patient_across_studies as can_link_patient_across_studies,
    is_linkable_patient_id as is_linkable_patient_id,
    is_linkable_uid as is_linkable_uid,
    patient_id_scope as patient_id_scope,
)
from pydicom.datadict import tag_for_keyword
from pydicom.dataset import Dataset
from pydicom.valuerep import PersonName


def _text(dataset: Dataset, key: str) -> str:
    value = dataset.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Expected a single identifier")
    return value.strip()


def qualified_patient_key(patient_id: str | None, issuer: str | None, scope: PatientScope) -> tuple | None:
    """Extend stored identities only for sources that supply qualifiers."""
    return (patient_id, issuer, scope) if scope else scope


class SourcePatientKey(NamedTuple):
    """Strict identity for a current source. Never send the fields to the viewer."""
    patient_id: str | None
    issuer: str | None
    scope: PatientScope
    name_without_patient_id: str | None


def dataset_patient_key(dataset: Dataset) -> SourcePatientKey | None:
    scope = patient_id_scope(dataset)
    if scope is None:
        return None
    try:
        patient_id = _text(dataset, "PatientID") or None
        issuer = _text(dataset, "IssuerOfPatientID") or None
        name = None if patient_id else dataset.get("PatientName")
        if name is not None and not isinstance(name, (str, PersonName)):
            return None
        return SourcePatientKey(patient_id, issuer, scope, str(name or "").strip() or None)
    except ValueError:
        return None


PATIENT_ID_NAMESPACE = ("IssuerOfPatientID", "TypeOfPatientID", "IssuerOfPatientIDQualifiersSequence")
PATIENT_ID_NAMESPACE_TAGS = frozenset(map(tag_for_keyword, PATIENT_ID_NAMESPACE))


def derived_image_reference(source: Dataset | None) -> Dataset | None:
    """Keep a namespace only with its original ID and no identity-removal flag.

    Do not edit the cached dataset or duplicate its pixel buffer.
    """
    if source is None or PATIENT_ID_NAMESPACE_TAGS.isdisjoint(source.keys()):
        return source
    if (str(source.get("PatientID") or "").strip()
            and str(source.get("PatientIdentityRemoved") or "").strip().upper() in ("", "NO")):
        return source
    return Dataset({tag: element for tag, element in source.items() if tag not in PATIENT_ID_NAMESPACE_TAGS})
