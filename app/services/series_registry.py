import io
import os
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING
from urllib.parse import quote
from uuid import uuid4

import numpy as np
import pydicom
from fastapi import HTTPException
from PIL import Image, ImageOps
from pydicom.uid import (
    BasicTextSRStorage,
    Comprehensive3DSRStorage,
    ComprehensiveSRStorage,
    EnhancedSRStorage,
    ExtensibleSRStorage,
    KeyObjectSelectionDocumentStorage,
    MammographyCADSRStorage,
    ProcedureLogStorage,
    SegmentationStorage,
)

from app.core.logging import get_logger
from app.core.source_file import FileStamp
from app.core.upload_lease import UploadLease
from app.core.workspace import DEFAULT_WORKSPACE_ID, WORKSPACE_QUERY_PARAM, normalize_workspace_id
from app.models.viewer import InstanceRecord, SeriesRecord
from app.schemas.dicom import DicomCompatibilityIssue, LoadFolderRequest, LoadFolderResponse, SeriesSummary
from app.services.dicom_cache import dicom_cache
from app.services.pixel_codecs import ENHANCED_SCALAR_CLASSES
from app.services.series_references import (
    capture_instance_digests, deduplicate_instance_files, display_state, has_conflicting_sources,
    resolve_presentation_states,
)
from app.services.mr_display import ct_hu_supported, is_mr, mr_image_error, mr_volume_signature
from app.services.pet_quantification import build_pet_quantification_context, whole_body_reference_key
from app.services.dicom_compatibility import build_dicom_compatibility_issues, build_series_view_capabilities
from app.services.dicom_gsps_import_service import is_gsps_dataset, parse_gsps_dataset
from app.services.four_d_service import four_d_service
from app.services.gated_ct import source_from_header
from app.services.pet_quantification import derive_pet_auto_range
from app.services.pseudocolor import (
    DEFAULT_PSEUDOCOLOR_PRESET,
    apply_pseudocolor,
    normalize_pseudocolor_preset,
    pseudocolor_background_color,
)

if TYPE_CHECKING:
    from app.services.segmentation.store import SegmentationStore


logger = get_logger(__name__)
SERIES_THUMBNAIL_SIZE = (96, 96)
MONTAGE_TILE_DEFAULT_SIZE = 256
MONTAGE_TILE_MIN_SIZE = 96
MONTAGE_TILE_MAX_SIZE = 512
MONTAGE_TILE_CACHE_LIMIT = 512
MONTAGE_TILE_CACHE_MAX_BYTES = 256 * 1024 * 1024
MONTAGE_SCALAR_TILE_CACHE_LIMIT = 512
MONTAGE_SCALAR_TILE_CACHE_MAX_BYTES = 256 * 1024 * 1024
DICOM_SR_SOP_CLASS_UIDS = {
    str(BasicTextSRStorage),
    str(EnhancedSRStorage),
    str(ComprehensiveSRStorage),
    str(Comprehensive3DSRStorage),
    str(ExtensibleSRStorage),
    str(ProcedureLogStorage),
    str(MammographyCADSRStorage),
    str(KeyObjectSelectionDocumentStorage),
}

# DICOM instances frequently have no filename suffix, so accept unknown suffixes and
# only skip the common archive, metadata, and operating-system byproducts that can
# never be an image instance.
NON_DICOM_SCAN_SUFFIXES = frozenset({
    ".7z",
    ".bz2",
    ".csv",
    ".db",
    ".gz",
    ".html",
    ".htm",
    ".json",
    ".log",
    ".md",
    ".pdf",
    ".rar",
    ".tar",
    ".tgz",
    ".txt",
    ".webp",
    ".xml",
    ".xz",
    ".yaml",
    ".yml",
    ".zip",
    ".zst",
})

# Folder and archive imports only need these fields to group instances and build
# lightweight series cards. Pixel data is intentionally excluded and richer
# metadata is read on demand by the viewer APIs.
SCAN_HEADER_TAGS = (
    "SOPClassUID",
    "SOPInstanceUID",
    "SeriesInstanceUID",
    "StudyInstanceUID",
    "PatientID",
    "IssuerOfPatientID",
    "PatientName",
    "StudyDate",
    "StudyDescription",
    "AccessionNumber",
    "Modality",
    "SeriesDescription",
    "InstanceNumber",
    "Rows",
    "Columns",
    "PhotometricInterpretation",
    "SamplesPerPixel",
    "PixelSpacing",
    "ImagerPixelSpacing",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "RescaleSlope",
    "RescaleIntercept",
    "WindowWidth",
    "WindowCenter",
    "NumberOfFrames",
    "ImageType",
    "FrameOfReferenceUID",
    "RepetitionTime",
    "EchoTime",
    "EchoNumbers",
    "InversionTime",
    "FlipAngle",
    "TemporalPositionIdentifier",
    "ComplexImageComponent",
    "MRDiffusionSequence",
    "RescaleType",
    "ModalityLUTSequence",
    "MultienergyCTAcquisition", "DerivationDescription", "DerivationCodeSequence", "SourceImageSequence",
    "SeriesType", "DecayCorrection", "DecayCorrectionDateTime", "AcquisitionDateTime",
    "AcquisitionDate", "AcquisitionTime", "SeriesDate", "SeriesTime", "TimezoneOffsetFromUTC",
    "AcquisitionUID", "ConvolutionKernel", "ReconstructionAlgorithm",
)


class SeriesRegistry:
    def publication_guard(self):
        """Pin registrations during publication; order: mask store, series, view.

        Source capture/hashing and worker waits must happen before this guard.
        Ordinary lookup/rendering never takes this mutation-only guard.
        """
        return self._publication_lock

    def __init__(self) -> None:
        self._publication_lock = RLock()
        self._series_by_id: dict[str, SeriesRecord] = {}
        self._registration_versions: dict[str, object] = {}
        self._display_states: dict[str, dict[str, tuple]] = {}
        self._series_id_by_key: dict[str, str] = {}
        self._series_id_by_instance_path: dict[str, str] = {}
        self._montage_tile_cache: OrderedDict[tuple[object, ...], bytes] = OrderedDict()
        self._montage_tile_cache_bytes = 0
        self._montage_scalar_tile_cache: OrderedDict[tuple[object, ...], np.ndarray] = OrderedDict()
        self._montage_scalar_tile_cache_bytes = 0
        self._lock = RLock()

    @staticmethod
    def _build_series_folder_partition_key(folder: Path, path: Path) -> str:
        try:
            relative_parent = path.parent.relative_to(folder)
            relative_parent_text = relative_parent.as_posix().strip()
        except ValueError:
            relative_parent_text = path.parent.as_posix().strip()
        return "" if relative_parent_text in {"", "."} else relative_parent_text

    @staticmethod
    def _build_series_phase_partition_key(folder: Path, path: Path, dataset) -> str:
        try:
            relative_parent = path.parent.relative_to(folder)
            relative_parent_text = " ".join(part for part in relative_parent.parts if part not in ("", "."))
        except ValueError:
            relative_parent_text = path.parent.name

        phase = four_d_service.extract_phase_from_text(
            getattr(dataset, "SeriesDescription", None),
            relative_parent_text,
            path.stem,
        )
        return phase.label_value if phase is not None else ""

    @classmethod
    def _build_series_key(cls, folder: Path, series_instance_uid: str | None, fallback_path: Path,
                          dataset, *, object_type: str = "IMAGE") -> str:
        # Exports and de-identification can reuse a SeriesInstanceUID for
        # unrelated cases. Keep the same partitions on scans and file selection.
        identity = tuple(cls._safe_header_text(getattr(dataset, keyword, None)) for keyword in (
            "StudyInstanceUID", "PatientID", "IssuerOfPatientID", "Modality",
        ))
        if series_instance_uid:
            folder_partition_key = cls._build_series_folder_partition_key(folder, fallback_path)
            phase_partition_key = cls._build_series_phase_partition_key(folder, fallback_path, dataset)
            return repr((identity, object_type, str(series_instance_uid), folder_partition_key, phase_partition_key))
        return repr((identity, object_type, None, fallback_path.parent.resolve().as_posix()))

    @staticmethod
    def _build_instance_path_key(path: Path) -> str:
        return path.resolve().as_posix()

    @staticmethod
    def _build_workspace_scoped_key(workspace_id: str, key: str) -> str:
        return f"{normalize_workspace_id(workspace_id)}::{key}"

    @staticmethod
    def is_dicom_candidate_name(path: Path) -> bool:
        """Return whether a filename is worth passing to the DICOM header reader."""

        if path.name.startswith(".") or "__MACOSX" in path.parts:
            return False
        return path.suffix.lower() not in NON_DICOM_SCAN_SUFFIXES

    @classmethod
    def is_dicom_scan_candidate(cls, path: Path) -> bool:
        """Return whether an existing file is worth passing to the DICOM header reader."""

        return path.is_file() and cls.is_dicom_candidate_name(path)

    @classmethod
    def _resolve_scan_target(cls, folder_path: str) -> tuple[Path, list[Path]]:
        """Normalize an input file or folder path into a scan root and file list."""

        target = Path(folder_path).expanduser().resolve()
        if not target.exists():
            raise HTTPException(status_code=404, detail="DICOM path not found")
        if target.is_file():
            return target.parent, [target] if cls.is_dicom_scan_candidate(target) else []
        if target.is_dir():
            return target, cls._collect_scan_candidates(target)
        raise HTTPException(status_code=404, detail="DICOM path is not a file or folder")

    @classmethod
    def _collect_scan_candidates(cls, root: Path) -> list[Path]:
        """Recursively collect candidates without materializing every directory entry first."""

        candidates: list[Path] = []
        pending = [root]
        while pending:
            current_dir = pending.pop()
            try:
                with os.scandir(current_dir) as entries:
                    for entry in entries:
                        if entry.name.startswith(".") or entry.name == "__MACOSX":
                            continue
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                pending.append(Path(entry.path))
                            elif entry.is_file(follow_symlinks=False):
                                path = Path(entry.path)
                                if cls.is_dicom_candidate_name(path):
                                    candidates.append(path)
                        except OSError:
                            continue
            except OSError:
                continue
        return sorted(candidates)

    @staticmethod
    def _read_dataset_header(path: Path):
        try:
            dataset = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                specific_tags=SCAN_HEADER_TAGS,
                force=True,
            )
            # PET calibration can depend on a relocated private decay time or a
            # source-frame RWVM. Keep only the resolved mappings in the registry.
            pet = str(getattr(dataset, "Modality", "")).strip().upper() in {"PT", "PET"}
            if is_gsps_dataset(dataset) or pet:
                return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            return dataset
        except Exception:
            return None

    @staticmethod
    def _safe_header_text(value) -> str | None:
        text = str(value or "").strip()
        return text or None

    @staticmethod
    def _has_header_value(dataset, keyword: str) -> bool:
        value = getattr(dataset, keyword, None)
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        try:
            return len(value) > 0
        except TypeError:
            return True

    @staticmethod
    def _safe_positive_int(value) -> int | None:
        try:
            resolved = int(float(str(value).strip()))
        except (OverflowError, TypeError, ValueError):
            return None
        return resolved if resolved > 0 else None

    @staticmethod
    def _safe_numeric_pair(value) -> tuple[float, float] | None:
        resolved = SeriesRegistry._safe_numeric_tuple(value, 2)
        return (resolved[0], resolved[1]) if resolved is not None else None

    @staticmethod
    def _safe_numeric_tuple(value, length: int) -> tuple[float, ...] | None:
        if value is None:
            return None
        if isinstance(value, str):
            parts = value.replace("\\", " ").split()
        else:
            try:
                parts = list(value)
            except TypeError:
                return None
        if len(parts) < length:
            return None
        try:
            resolved = tuple(float(item) for item in parts[:length])
        except (TypeError, ValueError):
            return None
        return resolved if all(np.isfinite(item) for item in resolved) else None

    @staticmethod
    def _sort_instances(instances: Iterable[InstanceRecord]) -> list[InstanceRecord]:
        resolved = list(instances)
        if not resolved:
            return resolved

        first_orientation = next(
            (instance.image_orientation_patient for instance in resolved if instance.image_orientation_patient),
            None,
        )
        if first_orientation is not None and all(instance.image_position_patient is not None for instance in resolved):
            row = np.asarray(first_orientation[:3], dtype=np.float64)
            column = np.asarray(first_orientation[3:], dtype=np.float64)
            normal = np.cross(row, column)
            normal_norm = float(np.linalg.norm(normal))
            if normal_norm > 1e-6:
                normal /= normal_norm
                aligned = True
                for instance in resolved:
                    orientation = instance.image_orientation_patient
                    if orientation is None:
                        aligned = False
                        break
                    current_normal = np.cross(
                        np.asarray(orientation[:3], dtype=np.float64),
                        np.asarray(orientation[3:], dtype=np.float64),
                    )
                    current_norm = float(np.linalg.norm(current_normal))
                    if current_norm <= 1e-6 or abs(float(np.dot(current_normal / current_norm, normal))) < 0.999:
                        aligned = False
                        break
                if aligned:
                    return sorted(
                        resolved,
                        key=lambda instance: (
                            float(np.dot(np.asarray(instance.image_position_patient, dtype=np.float64), normal)),
                            instance.instance_number,
                            instance.path.as_posix(),
                        ),
                    )

        return sorted(resolved, key=lambda instance: (instance.instance_number, instance.path.as_posix()))

    @staticmethod
    def _get_transfer_syntax_info(dataset) -> tuple[str | None, str | None, bool]:
        file_meta = getattr(dataset, "file_meta", None)
        transfer_syntax = getattr(file_meta, "TransferSyntaxUID", None)
        if transfer_syntax is None:
            return (None, None, False)

        transfer_syntax_uid = str(transfer_syntax).strip() or None
        transfer_syntax_name = str(getattr(transfer_syntax, "name", None) or transfer_syntax_uid or "").strip() or None
        return (
            transfer_syntax_uid,
            transfer_syntax_name,
            bool(getattr(transfer_syntax, "is_compressed", False)),
        )

    @staticmethod
    def _is_sr_dataset(dataset) -> bool:
        sop_class_uid = str(getattr(dataset, "SOPClassUID", "") or "").strip()
        modality = str(getattr(dataset, "Modality", "") or "").strip().upper()
        return sop_class_uid in DICOM_SR_SOP_CLASS_UIDS or modality == "SR"

    @classmethod
    def _is_readable_dicom(cls, dataset) -> bool:
        if is_gsps_dataset(dataset) or cls._is_sr_dataset(dataset):
            return False
        return bool("PixelData" in dataset or (getattr(dataset, "Rows", None) and getattr(dataset, "Columns", None)))

    def _resolve_existing_series_id(self, workspace_id: str, series_key: str, path: Path) -> str | None:
        return self._series_id_by_instance_path.get(
            self._build_workspace_scoped_key(workspace_id, self._build_instance_path_key(path))
        ) or self._series_id_by_key.get(self._build_workspace_scoped_key(workspace_id, series_key))

    def _get_or_create_grouped_series(
        self,
        *,
        workspace_id: str,
        grouped: dict[str, SeriesRecord],
        instance_keys_by_series_key: dict[str, set[str]],
        folder: Path,
        path: Path,
        dataset,
    ) -> tuple[str, SeriesRecord]:
        series_instance_uid = getattr(dataset, "SeriesInstanceUID", None)
        series_key = self._build_series_key(folder, series_instance_uid, path, dataset)
        series = grouped.get(series_key)
        if series is not None:
            return (series_key, series)

        series = SeriesRecord(
            series_id=str(uuid4()),
            folder_path=str(folder),
            series_instance_uid=series_instance_uid,
            study_instance_uid=self._safe_header_text(getattr(dataset, "StudyInstanceUID", None)),
            patient_id=self._safe_header_text(getattr(dataset, "PatientID", None)),
            patient_id_issuer=self._safe_header_text(getattr(dataset, "IssuerOfPatientID", None)),
            patient_name=self._safe_header_text(getattr(dataset, "PatientName", None)),
            study_date=self._safe_header_text(getattr(dataset, "StudyDate", None)),
            study_description=self._safe_header_text(getattr(dataset, "StudyDescription", None)),
            accession_number=self._safe_header_text(getattr(dataset, "AccessionNumber", None)),
            modality=self._safe_header_text(getattr(dataset, "Modality", None)),
            series_description=self._safe_header_text(getattr(dataset, "SeriesDescription", None)),
            workspace_id=workspace_id,
        )
        grouped[series_key] = series
        instance_keys_by_series_key[series_key] = set()
        return (series_key, series)

    def _get_or_create_grouped_document_series(
        self,
        *,
        workspace_id: str,
        grouped: dict[str, SeriesRecord],
        instance_keys_by_series_key: dict[str, set[str]],
        folder: Path,
        path: Path,
        dataset,
        fallback_modality: str,
        fallback_series_description: str,
        standard_object_type: str,
    ) -> tuple[str, SeriesRecord]:
        series_instance_uid = getattr(dataset, "SeriesInstanceUID", None)
        series_key = self._build_series_key(folder, series_instance_uid, path, dataset, object_type=standard_object_type)
        series = grouped.get(series_key)
        if series is not None:
            return (series_key, series)

        series = SeriesRecord(
            series_id=str(uuid4()),
            folder_path=str(folder),
            series_instance_uid=series_instance_uid,
            study_instance_uid=self._safe_header_text(getattr(dataset, "StudyInstanceUID", None)),
            patient_id=self._safe_header_text(getattr(dataset, "PatientID", None)),
            patient_id_issuer=self._safe_header_text(getattr(dataset, "IssuerOfPatientID", None)),
            patient_name=self._safe_header_text(getattr(dataset, "PatientName", None)),
            study_date=self._safe_header_text(getattr(dataset, "StudyDate", None)),
            study_description=self._safe_header_text(getattr(dataset, "StudyDescription", None)),
            accession_number=self._safe_header_text(getattr(dataset, "AccessionNumber", None)),
            modality=self._safe_header_text(getattr(dataset, "Modality", None)) or fallback_modality,
            series_description=self._safe_header_text(getattr(dataset, "SeriesDescription", None))
            or fallback_series_description,
            workspace_id=workspace_id,
            is_image_series=False,
            standard_object_type=standard_object_type,
            preferred_view_type="Tag",
        )
        grouped[series_key] = series
        instance_keys_by_series_key[series_key] = set()
        return (series_key, series)

    def _add_instance_to_grouped_series(
        self,
        *,
        series_key: str,
        series: SeriesRecord,
        instance_keys_by_series_key: dict[str, set[str]],
        path: Path,
        dataset,
        registered_stamp: FileStamp | None = None,
    ) -> None:
        instance_key = self._build_series_instance_key(path, dataset)
        if instance_key in instance_keys_by_series_key[series_key]:
            return
        instance_keys_by_series_key[series_key].add(instance_key)
        instance = self._build_instance_record(path, dataset, len(series.instances) + 1)
        instance.registered_stamp = registered_stamp
        instance.instance_key = instance_key
        series.instances.append(instance)

    @staticmethod
    def _build_instance_record(path: Path, dataset, default_instance_number: int) -> InstanceRecord:
        instance_number = SeriesRegistry._resolve_instance_number(
            getattr(dataset, "InstanceNumber", None),
            default_instance_number,
        )
        transfer_syntax_uid, transfer_syntax_name, transfer_syntax_is_compressed = (
            SeriesRegistry._get_transfer_syntax_info(dataset)
        )
        media_storage_uid = SeriesRegistry._safe_header_text(
            getattr(getattr(dataset, "file_meta", None), "MediaStorageSOPInstanceUID", None)
        )
        pet = str(getattr(dataset, "Modality", "")).strip().upper() in {"PT", "PET"}
        pet_reference = whole_body_reference_key(dataset) if pet else None
        return InstanceRecord(
            path=path,
            gated_ct_source=source_from_header(dataset),
            frame_of_reference_uid=str(getattr(dataset, "FrameOfReferenceUID", "") or "") or None,
            sop_instance_uid=getattr(dataset, "SOPInstanceUID", None),
            sop_class_uid=SeriesRegistry._safe_header_text(getattr(dataset, "SOPClassUID", None)),
            media_storage_sop_instance_uid=media_storage_uid,
            instance_number=instance_number,
            rows=getattr(dataset, "Rows", None),
            columns=getattr(dataset, "Columns", None),
            transfer_syntax_uid=transfer_syntax_uid,
            transfer_syntax_name=transfer_syntax_name,
            transfer_syntax_is_compressed=transfer_syntax_is_compressed,
            photometric_interpretation=SeriesRegistry._safe_header_text(
                getattr(dataset, "PhotometricInterpretation", None)
            ),
            samples_per_pixel=SeriesRegistry._safe_positive_int(getattr(dataset, "SamplesPerPixel", None)),
            pixel_spacing=SeriesRegistry._safe_numeric_pair(getattr(dataset, "PixelSpacing", None)),
            imager_pixel_spacing=SeriesRegistry._safe_numeric_pair(getattr(dataset, "ImagerPixelSpacing", None)),
            image_orientation_patient=SeriesRegistry._safe_numeric_tuple(
                getattr(dataset, "ImageOrientationPatient", None),
                6,
            ),
            image_position_patient=SeriesRegistry._safe_numeric_tuple(
                getattr(dataset, "ImagePositionPatient", None),
                3,
            ),
            has_image_orientation_patient=SeriesRegistry._has_header_value(dataset, "ImageOrientationPatient"),
            has_image_position_patient=SeriesRegistry._has_header_value(dataset, "ImagePositionPatient"),
            has_rescale_slope=SeriesRegistry._has_header_value(dataset, "RescaleSlope"),
            has_rescale_intercept=SeriesRegistry._has_header_value(dataset, "RescaleIntercept"),
            has_window_width=SeriesRegistry._has_header_value(dataset, "WindowWidth"),
            has_window_center=SeriesRegistry._has_header_value(dataset, "WindowCenter"),
            number_of_frames=SeriesRegistry._safe_positive_int(getattr(dataset, "NumberOfFrames", None)),
            enhanced_image=getattr(dataset, "SOPClassUID", None) in ENHANCED_SCALAR_CLASSES,
            mr_volume_signature=mr_volume_signature(dataset),
            pet_start_reference=pet_reference,
            pet_quantification=build_pet_quantification_context(dataset, series_reference=pet_reference) if pet else None,
            has_pet_rwvm=pet and bool(dataset.get("RealWorldValueMappingSequence")),
            ct_hu_supported=ct_hu_supported(dataset),
            mr_image_error=mr_image_error(dataset),
            mr_localizer=is_mr(dataset) and bool({"LOCALIZER", "SCOUT"}.intersection(getattr(dataset, "ImageType", ()))),
        )

    @staticmethod
    def _resolve_instance_number(value, fallback: int) -> int:
        try:
            raw_value = str(value).strip()
            if not raw_value:
                return fallback
            return int(float(raw_value))
        except (OverflowError, TypeError, ValueError):
            return fallback

    def _build_series_instance_key(self, path: Path, dataset) -> str:
        sop_instance_uid = str(getattr(dataset, "SOPInstanceUID", None) or "").strip()
        media_storage_uid = str(
            getattr(getattr(dataset, "file_meta", None), "MediaStorageSOPInstanceUID", None) or ""
        ).strip()
        path_key = self._build_instance_path_key(path)
        return f"{sop_instance_uid}::{media_storage_uid}::{path_key}"

    def _collect_grouped_series(self, folder: Path, scan_paths: list[Path], workspace_id: str,
                                known_digests: dict[FileStamp, bytes]) -> dict[str, SeriesRecord]:
        grouped: dict[str, SeriesRecord] = {}
        instance_keys_by_series_key: dict[str, set[str]] = {}

        for path in scan_paths:
            # Associate the header and the byte digest with the same version of this file.
            try:
                stamp = FileStamp.from_path(path)
            except OSError:
                continue
            dataset = self._read_dataset_header(path)
            if dataset is None:
                continue

            gsps = is_gsps_dataset(dataset)
            seg = getattr(dataset, "SOPClassUID", None) == SegmentationStorage
            if gsps or seg or self._is_sr_dataset(dataset):
                modality = "PR" if gsps else "SEG" if seg else "SR"
                object_name = "GSPS" if gsps else modality
                series_key, series = self._get_or_create_grouped_document_series(
                    workspace_id=workspace_id,
                    grouped=grouped,
                    instance_keys_by_series_key=instance_keys_by_series_key,
                    folder=folder,
                    path=path,
                    dataset=dataset,
                    fallback_modality=modality,
                    fallback_series_description=f"DICOM {object_name}",
                    standard_object_type=f"DICOM_{object_name}",
                )
                self._add_instance_to_grouped_series(
                    series_key=series_key,
                    series=series,
                    instance_keys_by_series_key=instance_keys_by_series_key,
                    path=path,
                    dataset=dataset,
                    registered_stamp=stamp,
                )
                if gsps:
                    series.gsps_records_by_path[path] = parse_gsps_dataset(dataset, path)
                continue

            if not self._is_readable_dicom(dataset):
                continue

            series_key, series = self._get_or_create_grouped_series(
                workspace_id=workspace_id,
                grouped=grouped,
                instance_keys_by_series_key=instance_keys_by_series_key,
                folder=folder,
                path=path,
                dataset=dataset,
            )

            self._add_instance_to_grouped_series(
                series_key=series_key,
                series=series,
                instance_keys_by_series_key=instance_keys_by_series_key,
                path=path,
                dataset=dataset,
                registered_stamp=stamp,
            )

        for series in grouped.values():
            try:
                capture_instance_digests(series, known_digests)
            except OSError as exc:
                raise HTTPException(409, "DICOM source changed during import; reload the folder.") from exc
        return grouped

    def _index_series_instances(self, series: SeriesRecord) -> None:
        for instance in series.instances:
            self._series_id_by_instance_path[
                self._build_workspace_scoped_key(series.workspace_id, self._build_instance_path_key(instance.path))
            ] = series.series_id

    def _register_series(self, series_key: str, series: SeriesRecord) -> None:
        series.instances[:] = self._sort_instances(series.instances)
        if series.source_lease is not None:
            series.source_lease.mark_published()
        self._publish_registration(series)
        self._series_id_by_key[self._build_workspace_scoped_key(series.workspace_id, series_key)] = series.series_id
        self._index_series_instances(series)

    def _build_series_summary(self, series: SeriesRecord) -> SeriesSummary:
        first = series.instances[0]
        return SeriesSummary(
            seriesId=series.series_id,
            seriesInstanceUid=series.series_instance_uid,
            studyInstanceUid=series.study_instance_uid,
            patientId=series.patient_id,
            patientName=series.patient_name,
            studyDate=series.study_date,
            studyDescription=series.study_description,
            accessionNumber=series.accession_number,
            modality=series.modality,
            seriesDescription=series.series_description,
            instanceCount=len(series.instances),
            width=first.columns,
            height=first.rows,
            thumbnailSrc="",
            thumbnailUrl=(
                self._build_series_thumbnail_url(series.series_id, series.workspace_id)
                if series.is_image_series
                else ""
            ),
            folderPath=series.folder_path,
            isImageSeries=series.is_image_series,
            standardObjectType=series.standard_object_type,
            preferredViewType=series.preferred_view_type,
            compatibilityIssues=[],
            viewCapabilities=build_series_view_capabilities(series),
        )

    @staticmethod
    def _build_series_thumbnail_url(series_id: str, workspace_id: str = DEFAULT_WORKSPACE_ID) -> str:
        query = f"seriesId={quote(series_id, safe='')}"
        if normalize_workspace_id(workspace_id) != DEFAULT_WORKSPACE_ID:
            query = f"{query}&{WORKSPACE_QUERY_PARAM}={quote(workspace_id, safe='')}"
        return f"/api/v1/dicom/thumbnail?{query}"

    def get_series_thumbnail_png(self, series_id: str, workspace_id: str | None = None) -> bytes:
        with self._lock:
            series = self.get(series_id, workspace_id=workspace_id)
        thumbnail = self._build_series_thumbnail_png(series)
        if thumbnail is None:
            raise HTTPException(status_code=404, detail="Series thumbnail is not available")
        return thumbnail

    def get_montage_tile_webp(
        self,
        series_id: str,
        slice_index: int,
        *,
        size: int = MONTAGE_TILE_DEFAULT_SIZE,
        window_width: float | None = None,
        window_center: float | None = None,
        pseudocolor_preset: str | None = None,
        pet_unit: str | None = None,
        zoom: float = 1.0,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        rotation_degrees: float = 0.0,
        hor_flip: bool = False,
        ver_flip: bool = False,
        render_intent: str = "final",
        workspace_id: str | None = None,
    ) -> bytes:
        """Render one isolated stack slice for the virtualized montage viewer."""

        with self._lock:
            series = self.get(series_id, workspace_id=workspace_id)
        if not series.is_image_series or not series.instances:
            raise HTTPException(status_code=400, detail="Series does not contain renderable image instances")
        if slice_index < 0 or slice_index >= len(series.instances):
            raise HTTPException(status_code=404, detail="Montage slice index is out of range")

        normalized_size = max(MONTAGE_TILE_MIN_SIZE, min(int(size), MONTAGE_TILE_MAX_SIZE))
        instance = series.instances[slice_index]
        reference_instance = series.instances[0]
        cache_key = instance.instance_key or instance.sop_instance_uid or self._build_instance_path_key(instance.path)
        preset = normalize_pseudocolor_preset(pseudocolor_preset)
        normalized_pet_unit = str(pet_unit or "").strip() or None
        normalized_zoom = max(0.25, min(float(zoom), 10.0))
        max_offset = max(0.5, (normalized_zoom - 1.0) / 2.0)
        normalized_offset_x = max(-max_offset, min(float(offset_x), max_offset))
        normalized_offset_y = max(-max_offset, min(float(offset_y), max_offset))
        normalized_rotation = float(rotation_degrees) % 360.0
        resolved_window_width = float(window_width) if window_width is not None else None
        resolved_window_center = float(window_center) if window_center is not None else None
        normalized_render_intent = "preview" if str(render_intent).strip().lower() == "preview" else "final"
        tile_cache_key = (
            normalize_workspace_id(series.workspace_id),
            series.series_id,
            dicom_cache.build_registered_content_key(reference_instance),
            dicom_cache.build_registered_content_key(instance),
            normalized_size,
            resolved_window_width,
            resolved_window_center,
            preset,
            normalized_pet_unit,
            round(normalized_zoom, 4),
            round(normalized_offset_x, 4),
            round(normalized_offset_y, 4),
            round(normalized_rotation, 4),
            bool(hor_flip),
            bool(ver_flip),
        )
        if normalized_render_intent == "final":
            with self._lock:
                cached_tile = self._montage_tile_cache.get(tile_cache_key)
                if cached_tile is not None:
                    self._montage_tile_cache.move_to_end(tile_cache_key)
                    return cached_tile

        try:
            cached = dicom_cache.get_registered(instance, cache_key)
            source_pixels = np.asarray(cached.source_pixels)
            is_pet_series = str(series.modality or "").strip().upper() in {"PT", "PET"}
            actual_pet_unit: str | None = None
            pet_mapping = None
            pet_window_width = resolved_window_width
            pet_window_center = resolved_window_center
            if is_pet_series:
                # Import lazily to avoid a module cycle while retaining exactly
                # the same PET unit/SUV conversion used by the standalone view.
                from app.services.viewer_service import viewer_service

                pet_mapping, actual_unit, _actual_label, _context = viewer_service._resolve_pet_display_mapping(
                    series,
                    normalized_pet_unit,
                    cached=cached,
                )
                actual_pet_unit = actual_unit
            scalar_pixels: np.ndarray | None = None
            scalar_cache_key: tuple[object, ...] | None = None
            if source_pixels.ndim == 2:
                scalar_cache_key = (
                    normalize_workspace_id(series.workspace_id),
                    series.series_id,
                    dicom_cache.build_registered_content_key(reference_instance),
                    dicom_cache.build_registered_content_key(instance),
                    normalized_size,
                    actual_pet_unit,
                )
                with self._lock:
                    scalar_pixels = self._montage_scalar_tile_cache.get(scalar_cache_key)
                    if scalar_pixels is not None:
                        self._montage_scalar_tile_cache.move_to_end(scalar_cache_key)
            if is_pet_series:
                mapped_pixels: np.ndarray | None = None
                if scalar_pixels is None or pet_window_width is None or pet_window_center is None:
                    mapped_pixels = (
                        np.asarray(cached.source_pixels, dtype=np.float32) * np.float32(pet_mapping.scale)
                        + np.float32(pet_mapping.offset)
                    )
                if pet_window_width is None or pet_window_width <= 0 or pet_window_center is None:
                    auto_low, auto_high = derive_pet_auto_range(mapped_pixels, actual_pet_unit)
                    if pet_window_width is None or pet_window_width <= 0:
                        pet_window_width = max(1e-6, auto_high - auto_low)
                    if pet_window_center is None:
                        pet_window_center = (auto_high + auto_low) / 2.0
                if scalar_pixels is None:
                    source_pixels = viewer_service._prepare_pet_standalone_source_pixels(
                        mapped_pixels,
                        pet_window_width,
                        pet_window_center,
                    )
            source_table_active = False
            if source_pixels.ndim == 3 and source_pixels.shape[-1] in (3, 4):
                image = Image.fromarray(np.asarray(source_pixels[..., :3], dtype=np.uint8))
                image = self._contain_montage_image(image, normalized_size, instance, Image.Resampling.BILINEAR)
                canvas = Image.new("RGB", (normalized_size, normalized_size), (0, 0, 0))
            elif source_pixels.ndim == 2:
                lut = getattr(cached, "voi_lut", None)
                mask_invalid = is_mr(cached.dataset) or lut is not None
                if scalar_pixels is None:
                    pixels = np.asarray(source_pixels, dtype=np.float32)
                    if mask_invalid:
                        pixels = cached.numeric_pixels()
                    scalar_image = Image.fromarray(pixels, mode="F")
                    scalar_image = self._contain_montage_image(
                        scalar_image,
                        normalized_size,
                        instance,
                        Image.Resampling.BILINEAR,
                    )
                    scalar_canvas = Image.new("F", (normalized_size, normalized_size), float("nan") if mask_invalid else 0.0)
                    scalar_canvas.paste(
                        scalar_image,
                        ((normalized_size - scalar_image.width) // 2, (normalized_size - scalar_image.height) // 2),
                    )
                    scalar_pixels = np.asarray(scalar_canvas, dtype=np.float32).copy()
                    scalar_bytes = int(scalar_pixels.nbytes)
                    if scalar_cache_key is not None and scalar_bytes <= MONTAGE_SCALAR_TILE_CACHE_MAX_BYTES:
                        with self._lock:
                            replaced = self._montage_scalar_tile_cache.pop(scalar_cache_key, None)
                            if replaced is not None:
                                self._montage_scalar_tile_cache_bytes -= int(replaced.nbytes)
                            self._montage_scalar_tile_cache[scalar_cache_key] = scalar_pixels
                            self._montage_scalar_tile_cache_bytes += scalar_bytes
                            while (
                                len(self._montage_scalar_tile_cache) > MONTAGE_SCALAR_TILE_CACHE_LIMIT
                                or self._montage_scalar_tile_cache_bytes > MONTAGE_SCALAR_TILE_CACHE_MAX_BYTES
                            ):
                                _, evicted = self._montage_scalar_tile_cache.popitem(last=False)
                                self._montage_scalar_tile_cache_bytes = max(
                                    0,
                                    self._montage_scalar_tile_cache_bytes - int(evicted.nbytes),
                                )
                if lut is not None and resolved_window_width is None and resolved_window_center is None:
                    source_table_active = True
                    grayscale = lut.apply(scalar_pixels, cached.dataset.PhotometricInterpretation == "MONOCHROME1")
                else:
                    low, high = self._resolve_thumbnail_window(
                        scalar_pixels,
                        (
                            pet_window_width
                            if is_pet_series
                            else resolved_window_width
                            if resolved_window_width and resolved_window_width > 0
                            else cached.window_width
                        ),
                        (
                            pet_window_center
                            if is_pet_series
                            else resolved_window_center
                            if resolved_window_center is not None
                            else cached.window_center
                        ),
                    )
                    scale = high - low
                    if scale <= 0:
                        raise HTTPException(status_code=422, detail="Montage slice has no displayable pixel range")
                    clipped = np.nan_to_num(
                        np.clip(scalar_pixels, low, high),
                        nan=low,
                        posinf=high,
                        neginf=low,
                    )
                    grayscale = ((clipped - low) * (255.0 / scale)).astype(np.uint8)
                    if mask_invalid:
                        if str(cached.dataset.PhotometricInterpretation) == "MONOCHROME1":
                            grayscale = 255 - grayscale
                        grayscale[~np.isfinite(scalar_pixels)] = 0
                if preset == DEFAULT_PSEUDOCOLOR_PRESET:
                    canvas = Image.fromarray(grayscale)
                else:
                    canvas = Image.fromarray(apply_pseudocolor(grayscale, preset))
            else:
                raise HTTPException(status_code=422, detail="Montage slice pixel format is not supported")

            if source_pixels.ndim == 3 and source_pixels.shape[-1] in (3, 4):
                canvas.paste(image, ((normalized_size - image.width) // 2, (normalized_size - image.height) // 2))
            if hor_flip:
                canvas = ImageOps.mirror(canvas)
            if ver_flip:
                canvas = ImageOps.flip(canvas)
            if abs(normalized_rotation) > 1e-6:
                canvas = canvas.rotate(
                    -normalized_rotation,
                    resample=Image.Resampling.BILINEAR,
                    fillcolor=(
                        pseudocolor_background_color(preset)
                        if canvas.mode == "RGB"
                        else 0
                    ),
                )
            if (
                abs(normalized_zoom - 1.0) > 1e-6
                or abs(normalized_offset_x) > 1e-6
                or abs(normalized_offset_y) > 1e-6
            ):
                center = float(normalized_size) / 2.0
                inverse_zoom = 1.0 / normalized_zoom
                translate_x = normalized_offset_x * float(normalized_size)
                translate_y = normalized_offset_y * float(normalized_size)
                canvas = canvas.transform(
                    (normalized_size, normalized_size),
                    Image.Transform.AFFINE,
                    (
                        inverse_zoom,
                        0.0,
                        center - (center + translate_x) * inverse_zoom,
                        0.0,
                        inverse_zoom,
                        center - (center + translate_y) * inverse_zoom,
                    ),
                    resample=Image.Resampling.BILINEAR,
                    fillcolor=(
                        pseudocolor_background_color(preset)
                        if canvas.mode == "RGB"
                        else 0
                    ),
                )
            buffer = io.BytesIO()
            canvas.save(
                buffer,
                format="WEBP",
                lossless=source_table_active and normalized_render_intent == "final",
                quality=60 if normalized_render_intent == "preview" else 88,
                method=0 if normalized_render_intent == "preview" else 4,
            )
            payload = buffer.getvalue()
        except HTTPException:
            raise
        except Exception as exc:
            logger.debug(
                "failed to build montage tile series_id=%s slice_index=%s error=%s",
                series.series_id,
                slice_index,
                exc,
            )
            raise HTTPException(status_code=422, detail="Montage slice could not be decoded") from exc

        if normalized_render_intent == "final":
            with self._lock:
                payload_bytes = len(payload)
                if payload_bytes <= MONTAGE_TILE_CACHE_MAX_BYTES:
                    replaced = self._montage_tile_cache.pop(tile_cache_key, None)
                    if replaced is not None:
                        self._montage_tile_cache_bytes -= len(replaced)
                    self._montage_tile_cache[tile_cache_key] = payload
                    self._montage_tile_cache_bytes += payload_bytes
                    while (
                        len(self._montage_tile_cache) > MONTAGE_TILE_CACHE_LIMIT
                        or self._montage_tile_cache_bytes > MONTAGE_TILE_CACHE_MAX_BYTES
                    ):
                        _, evicted = self._montage_tile_cache.popitem(last=False)
                        self._montage_tile_cache_bytes = max(0, self._montage_tile_cache_bytes - len(evicted))
        return payload

    @staticmethod
    def _contain_montage_image(
        image: Image.Image,
        size: int,
        instance: InstanceRecord,
        resample: Image.Resampling,
    ) -> Image.Image:
        spacing = instance.pixel_spacing or instance.imager_pixel_spacing or (1.0, 1.0)
        row_spacing = max(abs(float(spacing[0])), 1e-6)
        column_spacing = max(abs(float(spacing[1])), 1e-6)
        physical_width = max(float(image.width) * column_spacing, 1e-6)
        physical_height = max(float(image.height) * row_spacing, 1e-6)
        scale = min(float(size) / physical_width, float(size) / physical_height)
        target_size = (
            max(1, min(size, int(round(physical_width * scale)))),
            max(1, min(size, int(round(physical_height * scale)))),
        )
        return image.resize(target_size, resample=resample)

    def _build_series_thumbnail_png(self, series: SeriesRecord) -> bytes | None:
        if not series.is_image_series or not series.instances:
            return None

        thumbnail_instance = series.instances[len(series.instances) // 2]
        cache_key = thumbnail_instance.instance_key or thumbnail_instance.sop_instance_uid or self._build_instance_path_key(thumbnail_instance.path)

        try:
            cached = dicom_cache.get_registered(thumbnail_instance, cache_key)
            if cached.source_pixels.ndim == 3 and cached.source_pixels.shape[-1] in (3, 4):
                image = Image.fromarray(np.asarray(cached.source_pixels[..., :3], dtype=np.uint8))
                image = ImageOps.contain(image, SERIES_THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", SERIES_THUMBNAIL_SIZE, (0, 0, 0))
                canvas.paste(image, ((SERIES_THUMBNAIL_SIZE[0] - image.width) // 2, (SERIES_THUMBNAIL_SIZE[1] - image.height) // 2))

                buffer = io.BytesIO()
                canvas.save(buffer, format="PNG", optimize=True)
                return buffer.getvalue()

            pixels = np.asarray(cached.source_pixels, dtype=np.float32)
            if pixels.ndim != 2:
                return None
            lut = getattr(cached, "voi_lut", None)
            if lut is not None:
                normalized = lut.apply(cached.numeric_pixels(), cached.dataset.PhotometricInterpretation == "MONOCHROME1")
            else:
                if is_mr(cached.dataset):
                    pixels = cached.numeric_pixels()

                low, high = self._resolve_thumbnail_window(
                    pixels,
                    cached.window_width,
                    cached.window_center,
                )
                clipped = np.clip(pixels, low, high)
                scale = high - low
                if scale <= 0:
                    return None

                normalized = np.nan_to_num((clipped - low) * (255.0 / scale), nan=0.0).astype(np.uint8)
                if is_mr(cached.dataset):
                    if str(cached.dataset.PhotometricInterpretation) == "MONOCHROME1":
                        normalized = 255 - normalized
                    normalized[~np.isfinite(pixels)] = 0
            image = Image.fromarray(normalized)
            image = ImageOps.contain(image, SERIES_THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
            canvas = Image.new("L", SERIES_THUMBNAIL_SIZE, 0)
            canvas.paste(image, ((SERIES_THUMBNAIL_SIZE[0] - image.width) // 2, (SERIES_THUMBNAIL_SIZE[1] - image.height) // 2))

            buffer = io.BytesIO()
            canvas.save(buffer, format="PNG", optimize=True)
            return buffer.getvalue()
        except Exception as exc:
            if isinstance(exc, HTTPException) and exc.status_code == 409:
                raise
            logger.debug("failed to build series thumbnail series_id=%s error=%s", series.series_id, exc)
            return None

    @staticmethod
    def _resolve_thumbnail_window(
        pixels: np.ndarray,
        window_width: float | None,
        window_center: float | None,
    ) -> tuple[float, float]:
        if window_width is not None and window_width > 0 and window_center is not None:
            return (float(window_center - window_width / 2.0), float(window_center + window_width / 2.0))

        finite_values = np.asarray(pixels[np.isfinite(pixels)], dtype=np.float32)
        if finite_values.size == 0:
            return (0.0, 1.0)

        low = float(np.percentile(finite_values, 1.0))
        high = float(np.percentile(finite_values, 99.0))
        if high <= low:
            low = float(np.min(finite_values))
            high = float(np.max(finite_values))
        if high <= low:
            high = low + 1.0
        return (low, high)

    @staticmethod
    def _build_virtual_four_d_phase_series_id(series_id: str, phase_index: int) -> str:
        return f"{series_id}::phase::{phase_index}"

    def _register_virtual_four_d_phase_series(self, series_records: list[SeriesRecord]) -> list[SeriesRecord]:
        virtual_series_records: list[SeriesRecord] = []

        for series in series_records:
            if series.is_virtual:
                continue
            phase_groups = four_d_service.get_single_series_phase_groups(series)
            if len(phase_groups) < 2:
                continue

            for phase_index, (phase, instances) in enumerate(phase_groups):
                virtual_series = SeriesRecord(
                    series_id=self._build_virtual_four_d_phase_series_id(series.series_id, phase_index),
                    folder_path=series.folder_path,
                    series_instance_uid=series.series_instance_uid,
                    study_instance_uid=series.study_instance_uid,
                    patient_id=series.patient_id,
                    patient_id_issuer=series.patient_id_issuer,
                    patient_name=series.patient_name,
                    study_date=series.study_date,
                    study_description=series.study_description,
                    accession_number=series.accession_number,
                    modality=series.modality,
                    series_description=series.series_description,
                    workspace_id=series.workspace_id,
                    is_virtual=True,
                    source_series_id=series.series_id,
                    four_d_phase_sort_value=phase.sort_value,
                    four_d_phase_label_value=phase.label_value,
                    four_d_phase_source=phase.source,
                    instances=self._sort_instances(instances),
                    ambiguous_sop_instance_uids=series.ambiguous_sop_instance_uids.intersection(
                        i.sop_instance_uid for i in instances),
                    presentation_states_by_sop_uid={i.sop_instance_uid: series.presentation_states_by_sop_uid[i.sop_instance_uid]
                        for i in instances if i.sop_instance_uid in series.presentation_states_by_sop_uid},
                    source_lease=series.source_lease,
                )
                self._publish_registration(virtual_series)
                virtual_series_records.append(virtual_series)

        return virtual_series_records

    def _list_real_series_records(self, workspace_id: str | None = None) -> list[SeriesRecord]:
        normalized_workspace_id = normalize_workspace_id(workspace_id) if workspace_id is not None else None
        return [
            series
            for series in self._series_by_id.values()
            if not series.is_virtual and not series.gsps_fully_attached
            and (normalized_workspace_id is None or series.workspace_id == normalized_workspace_id)
        ]

    def ensure_four_d_phase_series(self, series_id: str, workspace_id: str | None = None) -> SeriesRecord:
        with self._publication_lock, self._lock:
            series = self.get(series_id, workspace_id=workspace_id)
            source_series = (
                self.get(series.source_series_id, workspace_id=workspace_id)
                if series.is_virtual and series.source_series_id
                else series
            )
            self._register_virtual_four_d_phase_series([source_series])
            return series

    def load_folder(
        self,
        payload: LoadFolderRequest,
        workspace_id: str | None = None,
        *,
        source_lease: UploadLease | None = None,
    ) -> LoadFolderResponse:
        from app.services.segmentation.store import segmentation_store

        normalized_workspace_id = normalize_workspace_id(workspace_id)
        with segmentation_store.publication_guard(normalized_workspace_id):
            with self._lock:
                known_digests = {
                    instance.registered_stamp: instance.content_digest
                    for series in self._series_by_id.values()
                    if series.workspace_id == normalized_workspace_id and not series.is_virtual
                    for instance in series.instances
                    if instance.registered_stamp is not None and instance.content_digest is not None
                }
            folder, scan_paths = self._resolve_scan_target(payload.folder_path)
            grouped = self._collect_grouped_series(folder, scan_paths, normalized_workspace_id, known_digests)
            folder_scan = Path(payload.folder_path).expanduser().is_dir()
            return self._publish_folder(normalized_workspace_id, folder, folder_scan, grouped, source_lease, segmentation_store)

    def _retain_selected_instances(self, incoming: SeriesRecord) -> None:
        """Desktop file selection submits one path at a time, not a folder snapshot."""
        if not incoming.series_instance_uid or len(incoming.instances) != 1:
            return
        selected = incoming.instances[0]

        # A previous scan may have started above this directory. Compare
        # siblings in their own directory, independently of the scan root.
        def phase_label(record: SeriesRecord) -> str:
            phase = four_d_service.extract_phase_from_text(record.series_description, record.instances[0].path.stem)
            return phase.label_value if phase else ""

        matches = [
            s for s in self._series_by_id.values()
            if s.workspace_id == incoming.workspace_id and not s.is_virtual and s.source_lease is None
            and s.series_instance_uid == incoming.series_instance_uid
            and s.standard_object_type == incoming.standard_object_type
            and s.study_instance_uid == incoming.study_instance_uid
            and s.patient_id == incoming.patient_id and s.patient_id_issuer == incoming.patient_id_issuer
            and s.modality == incoming.modality and s.instances and s.instances[0].path.parent == selected.path.parent
            and phase_label(s) == phase_label(incoming)
        ]
        if len(matches) != 1:
            return
        previous = matches[0]
        retained = []
        for instance in previous.instances:
            if instance.path == selected.path or instance.path.parent != selected.path.parent:
                continue
            try:
                if FileStamp.from_path(instance.path) == instance.registered_stamp:
                    retained.append(replace(instance))
                    if instance.path in previous.gsps_records_by_path:
                        incoming.gsps_records_by_path[instance.path] = previous.gsps_records_by_path[instance.path]
            except OSError:
                continue
        # Prefer the first selected path for identical copies. Conflicting
        # bytes for one SOP remain visible to the normal ambiguity checks.
        incoming.instances[:0] = retained

    def _publish_folder(
        self,
        normalized_workspace_id: str,
        folder: Path,
        folder_scan: bool,
        grouped: dict[str, SeriesRecord],
        source_lease: UploadLease | None,
        segmentation_store: "SegmentationStore",
    ) -> LoadFolderResponse:
        with self._publication_lock, self._lock:
            if not folder_scan and source_lease is None:
                for series in grouped.values():
                    self._retain_selected_instances(series)
            try:
                files_are_current = all(FileStamp.from_path(i.path) == i.registered_stamp
                                        for series in grouped.values() for i in series.instances)
            except OSError:
                files_are_current = False
            if not files_are_current:
                raise HTTPException(409, "DICOM source changed during import; reload the folder.")
            for series in grouped.values():
                deduplicate_instance_files(series)
            previous = [s for s in self._series_by_id.values()
                        if s.workspace_id == normalized_workspace_id and not s.is_virtual]
            # A shared logical series key normally survives a re-upload. Preserve
            # both live sources when their files give the same SOP different content.
            claimed = set()
            for key, incoming in grouped.items():
                existing_id = self._resolve_existing_series_id(normalized_workspace_id, key, incoming.instances[0].path)
                if existing_id is not None:
                    incoming.series_id = existing_id
                old = self._series_by_id.get(incoming.series_id)
                if incoming.series_id in claimed or (
                    old is not None
                    and not (folder_scan and all(i.path.is_relative_to(folder) for i in old.instances))
                    and {i.path for i in old.instances}.isdisjoint(i.path for i in incoming.instances)
                    and has_conflicting_sources(old, incoming)
                ):
                    incoming.series_id = str(uuid4())
                claimed.add(incoming.series_id)

            # Folder reloads replace records and can span workspaces. Preserve
            # existing ownership before replacing the registry's references.
            existing_leases = {
                instance.path: instance.source_lease
                for registered in self._series_by_id.values()
                for instance in registered.instances
                if instance.source_lease is not None
            } if source_lease is None else {}
            for series in grouped.values():
                series.source_lease = source_lease
                for instance in series.instances:
                    instance.source_lease = source_lease or existing_leases.get(instance.path)

            replaced_ids = claimed.intersection(self._series_by_id)
            removed_ids = {s.series_id for s in previous if folder_scan and s.series_id not in claimed
                           and s.instances and all(i.path.is_relative_to(folder) for i in s.instances)}
            # Removing the last attached GSPS changes the target even though
            # the hidden document never had a visible series card to remove.
            if not grouped and not removed_ids:
                raise HTTPException(status_code=404, detail="No readable DICOM series found in path")
            changed_ids = replaced_ids | removed_ids
            phase_ids = {s.series_id for s in self._series_by_id.values()
                         if s.is_virtual and s.source_series_id in changed_ids}
            retired_mask_series_ids = changed_ids | phase_ids
            if changed_ids:
                segmentation_store.retire_series(normalized_workspace_id, retired_mask_series_ids)
                self._registration_versions[normalized_workspace_id] = object()
                for series_id in removed_ids | phase_ids:
                    self._series_by_id.pop(series_id)
                self._series_id_by_instance_path = {k: v for k, v in self._series_id_by_instance_path.items()
                                                    if v not in changed_ids}
                self._series_id_by_key = {k: v for k, v in self._series_id_by_key.items() if v not in changed_ids}

            for series_key, series in grouped.items():
                self._register_series(series_key, series)
            targets = resolve_presentation_states(
                s for s in self._series_by_id.values() if s.workspace_id == normalized_workspace_id
            )
            real = self._list_real_series_records(normalized_workspace_id)
            virtual = self._register_virtual_four_d_phase_series(real)
            summaries = {s.series_id: self._build_series_summary(s) for s in real}
            four_d_service.apply_four_d_metadata(list(summaries.values()), [*real, *virtual])
            before = self._display_states.get(normalized_workspace_id, {})
            after = {s.series_id: display_state(s, summaries.get(s.series_id)) for s in (*real, *virtual)}
            changed = {sid for sid in before.keys() & after.keys() if before[sid] != after[sid]}
            removed = before.keys() - after.keys()
            if after:
                self._display_states[normalized_workspace_id] = after
            else:
                self._display_states.pop(normalized_workspace_id, None)
            primary = set(claimed)
            for doc in grouped.values():
                primary.update(targets.get(doc.series_id, ()))
            reported = primary | changed | (after.keys() - before.keys())
            series_list = [summaries[sid] for sid in reported if sid in summaries]
            series_list.sort(key=lambda item: (item.series_id not in primary, not item.is_image_series, item.series_id))
            return LoadFolderResponse(
                seriesId=series_list[0].series_id if series_list else None, seriesList=series_list,
                changedSeriesIds=sorted(changed), removedSeriesIds=sorted(removed),
                retiredMaskSeriesIds=sorted(retired_mask_series_ids),
            )

    def _publish_registration(self, series: SeriesRecord) -> None:
        # All writes run under the publication and registry locks. Tokens cannot
        # be reused by a workspace that is released and subsequently reopened.
        self._registration_versions[series.workspace_id] = object()
        self._series_by_id[series.series_id] = series

    def registration_version(self, workspace_id: str) -> object | None:
        with self._lock:
            return self._registration_versions.get(workspace_id)

    def registration_snapshot(self, workspace_id: str) -> tuple[object | None, list[SeriesRecord]]:
        with self._lock:
            return self.registration_version(workspace_id), self.list_all(workspace_id=workspace_id)

    def get(self, series_id: str, workspace_id: str | None = None) -> SeriesRecord:
        with self._lock:
            series = self._series_by_id.get(series_id)
            normalized_workspace_id = normalize_workspace_id(workspace_id) if workspace_id is not None else None
            if series is None or (
                normalized_workspace_id is not None and series.workspace_id != normalized_workspace_id
            ):
                raise HTTPException(status_code=404, detail="seriesId not found")
            return series

    def list_all(self, workspace_id: str | None = None) -> list[SeriesRecord]:
        with self._lock:
            normalized_workspace_id = normalize_workspace_id(workspace_id) if workspace_id is not None else None
            return [
                series
                for series in self._series_by_id.values()
                if not series.gsps_fully_attached
                and (normalized_workspace_id is None or series.workspace_id == normalized_workspace_id)
            ]

    def check_compatibility(self, series_id: str, workspace_id: str | None = None) -> list[DicomCompatibilityIssue]:
        series = self.get(series_id, workspace_id=workspace_id)
        if not series.is_image_series:
            return []
        return build_dicom_compatibility_issues(series)

    def clear(self, workspace_id: str | None = None) -> None:
        from app.services.dicom_seg_document import clear_document_cache
        self._clear_registered_series(workspace_id)
        clear_document_cache(workspace_id)
        # Drop retained HU/lease references only after releasing registry locks.
        from app.services.segmentation.sampling import mask_sampling
        mask_sampling.prune_sources()

    def _clear_registered_series(self, workspace_id: str | None = None) -> None:
        with self._publication_lock, self._lock:
            if workspace_id is not None:
                normalized_workspace_id = normalize_workspace_id(workspace_id)
                self._registration_versions.pop(normalized_workspace_id, None)
                self._display_states.pop(normalized_workspace_id, None)
                series_ids = {
                    series.series_id
                    for series in self._series_by_id.values()
                    if series.workspace_id == normalized_workspace_id
                }
                self._series_by_id = {
                    series_id: series
                    for series_id, series in self._series_by_id.items()
                    if series_id not in series_ids
                }
                self._series_id_by_key = {
                    key: series_id
                    for key, series_id in self._series_id_by_key.items()
                    if series_id not in series_ids
                }
                self._series_id_by_instance_path = {
                    key: series_id
                    for key, series_id in self._series_id_by_instance_path.items()
                    if series_id not in series_ids
                }
                self._montage_tile_cache = OrderedDict(
                    (key, value)
                    for key, value in self._montage_tile_cache.items()
                    if key[0] != normalized_workspace_id
                )
                self._montage_tile_cache_bytes = sum(len(value) for value in self._montage_tile_cache.values())
                self._montage_scalar_tile_cache = OrderedDict(
                    (key, value)
                    for key, value in self._montage_scalar_tile_cache.items()
                    if key[0] != normalized_workspace_id
                )
                self._montage_scalar_tile_cache_bytes = sum(
                    int(value.nbytes) for value in self._montage_scalar_tile_cache.values()
                )
                return
            self._series_by_id.clear()
            self._registration_versions.clear()
            self._display_states.clear()
            self._series_id_by_key.clear()
            self._series_id_by_instance_path.clear()
            self._montage_tile_cache.clear()
            self._montage_tile_cache_bytes = 0
            self._montage_scalar_tile_cache.clear()
            self._montage_scalar_tile_cache_bytes = 0


series_registry = SeriesRegistry()
