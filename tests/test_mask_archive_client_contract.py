from scripts.generate_openapi_types import render_types


def test_generated_mask_archive_operations_use_binary_bodies():
    operations = render_types().splitlines()
    export = next(line for line in operations if "path: '/api/v1/segmentation/archive/export'" in line)
    restore = next(line for line in operations if "path: '/api/v1/segmentation/archive/import'" in line)
    assert "request: MaskArchiveExportRequest; response: Uint8Array" in export
    assert "request: Blob; response: MaskArchiveImportResponse" in restore


def test_generated_dicom_seg_contract():
    declarations = render_types().splitlines()
    export = next(line for line in declarations if "path: '/api/v1/dicom/seg/{seriesId}/export'" in line)
    assert "request: SegExport; response: Uint8Array" in export
