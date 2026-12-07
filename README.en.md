# DicomVision Server

[中文说明](./README.md)

DicomVision Server is the FastAPI + Socket.IO backend for DicomVision. It provides DICOM discovery, PACS query and retrieval, 2D/MPR/4D/3D rendering, PET/CT fusion, segmentation, measurement, QA, export, and the backend bundle consumed by the desktop app.

## Architecture

The server is the authoritative execution layer for DICOM discovery, rendering, view state, export, and compute-intensive analysis. It exposes a stable REST + Socket.IO interface to the desktop, web, and mobile clients and can run either as a standalone service or inside a desktop bundle.

- **Rendering**: VTK-backed 2D/MPR/4D/3D rendering, a dedicated GPU-process option, WebRTC interactive 3D transport, and lossless settled WebP frames.
- **Import safety**: DICOM files, directories, ZIP, 7z, and RAR archives are accepted. Archive members are constrained by safe paths, entry counts, unpacked size, and compression ratio before they are scanned.
- **Deployment**: FastAPI + Socket.IO service for local, LAN, cloud, Docker, and embedded desktop-backend deployments.

## Repositories

- Server: [https://github.com/l5769389/DicomVisionServer](https://github.com/l5769389/DicomVisionServer)
- Client: [https://github.com/l5769389/DicomVisionClient](https://github.com/l5769389/DicomVisionClient)

## Capabilities

- Load DICOM folders, single files, browser uploads, ZIP/7z/RAR archives, and sample data.
- Serve thumbnails, corner info, DICOM tags, series, instances, 4D phase data, and view metadata.
- PACS DICOMweb QIDO/WADO and DIMSE C-ECHO/C-FIND/C-GET.
- 2D, Compare, Layout, MPR, oblique MPR, MIP, 3D VR, 3D Surface, 4D phase, and PET/CT Fusion rendering.
- 4D MPR keeps the patient-space (LPS) point and plane orientation across detected phases; it does not track tissue motion. Each phase must support MPR. A shared valid frame of reference permits different origins, spacings and slice counts when the standardized volume axes agree and the target covers the current point. With all frame UIDs absent, only identical grids retain legacy playback. There is no cross-frame registration or correction for a change in acquisition roll.
- For CT linked by a `Gated, n%` description, matching grids do not override conflicting acquisition UIDs, convolution kernels or reconstruction algorithms. Known identifiers are collected across all slices and must agree between series; legacy series without these tags may still group by explicit phase description. Neither acquisition nor content time identifies a phase, and a time gap alone cannot establish whether two series belong to the same acquisition.
- 3D adaptive presets, Surface parameters, remove-bed masking, freeform clipping, camera reset, and mobile viewport fitting.
- Measurement ROI metrics, MTF/FWHM, water phantom QA, realtime hover and draft interactions.
- MPR threshold segmentation, VOI, segmentation overlay metadata, and import/export data flow.
- DICOM tag edits, background jobs, selective DICOM metadata copies, DICOM SR/GSPS, and image export. Metadata copies do not remove text embedded in pixels and do not guarantee anonymity.
- Socket.IO image updates, view acknowledgements, progress events, error events, and playback state synchronization.

## Product Screenshots

Screenshots are maintained in the companion Client repository.

| PET/CT Fusion | PET/CT manual registration |
| --- | --- |
| <img src="https://raw.githubusercontent.com/l5769389/DicomVisionClient/main/screenshots/pet_ct_fusion.png" alt="PET/CT Fusion" width="420"> | <img src="https://raw.githubusercontent.com/l5769389/DicomVisionClient/main/screenshots/pet_ct_fusion_registration.png" alt="PET/CT manual registration" width="420"> |

| MPR / oblique | Segmentation and VOI |
| --- | --- |
| <img src="https://raw.githubusercontent.com/l5769389/DicomVisionClient/main/screenshots/mpr_rotate.png" alt="MPR oblique rotation" width="420"> | <img src="https://raw.githubusercontent.com/l5769389/DicomVisionClient/main/screenshots/segmentation_voi.png" alt="Segmentation and VOI" width="420"> |

| 4D | MTF/FWHM |
| --- | --- |
| <img src="https://raw.githubusercontent.com/l5769389/DicomVisionClient/main/screenshots/4D.png" alt="4D phase playback" width="420"> | <img src="https://raw.githubusercontent.com/l5769389/DicomVisionClient/main/screenshots/mtf_fwhm_1.png" alt="MTF and FWHM" width="420"> |

| PACS Browser | Mobile PET/CT |
| --- | --- |
| <img src="https://raw.githubusercontent.com/l5769389/DicomVisionClient/main/screenshots/pacs_dicom_import_1.png" alt="PACS Browser" width="420"> | <img src="https://raw.githubusercontent.com/l5769389/DicomVisionClient/main/screenshots/mobile_pet_ct_fusion.png" alt="Mobile PET/CT Fusion" width="260"> |

## Quick Start

```bash
uv sync
uv run python run.py
```

Default endpoints:

- HTTP: `http://127.0.0.1:8000`
- OpenAPI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- Socket.IO: `http://127.0.0.1:8000/socket.io`
- Health: `http://127.0.0.1:8000/health`

## Configuration

PNG and DICOM Secondary Capture burn corner labels, measurement text, and annotations into the pixels. Chinese text needs a font on the **backend host**: for example, Hiragino Sans GB on macOS, Microsoft YaHei on Windows, or the Debian `fonts-noto-cjk` package declared in the Dockerfile. Export returns 422 instead of substituting missing-glyph boxes when no supported font can render the selected text. Excluding the affected overlay still allows image export.

Common environment variables:

- `APP_ENV`: runtime environment, usually `production` for deployments.
- `APP_HOST` / `APP_PORT`: bind host and port.
- `DICOMVISION_3D_TRANSPORT`: fixed 3D frame transport selected at server startup (`webp` or `webrtc`).
- `DICOMVISION_WEBRTC_VIDEO_CODEC` / `DICOMVISION_WEBRTC_VIDEO_BITRATE_BPS`: WebRTC codec and target bitrate.
- `CORS_ORIGINS`: allowed frontend origins as a JSON array string, for example `["http://localhost:5173"]`.
- `WEB_SAMPLE_DICOM_PATH`: server-side sample DICOM path for web demo mode.
- `WEB_UPLOAD_DICOM_ROOT`: temporary storage root for browser-uploaded DICOM files.
- `WEB_UPLOAD_MAX_ARCHIVE_ENTRIES` / `WEB_UPLOAD_MAX_ARCHIVE_UNCOMPRESSED_BYTES` / `WEB_UPLOAD_MAX_ARCHIVE_COMPRESSION_RATIO`: archive-import safety limits.
- `DICOMVISION_PACS_CACHE_ROOT`: PACS download cache directory.
- `DICOMVISION_PACS_CACHE_TTL_SECONDS`: PACS cache retention time.

In WebRTC mode, continuous 3D previews use the low-latency video track and each settled operation is replaced by a lossless WebP final still.

## Common API

Base path: `/api/v1`

- `POST /dicom/loadFolder`
- `POST /dicom/upload`
- `POST /dicom/loadSample`
- `POST /dicom/tags`
- `POST /pacs/dicomweb/studies`
- `POST /pacs/dicomweb/series`
- `POST /pacs/dimse/studies`
- `POST /pacs/dimse/series`
- `POST /view/create`
- `POST /view/close`
- `POST /view/setSize`
- `POST /view/operation`
- `POST /view/export`
- `POST /view/mtf/analyze`
- `POST /view/qa/water/analyze`

Use `/docs` for exact request and response schemas.

## Desktop Bundle

Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build-desktop-bundle.ps1
```

Cross-platform Python script:

```bash
python3 scripts/build_desktop_bundle.py
```

Default output:

```text
dist/
  DicomVisionServer/
    DicomVisionServer.exe  # Windows
    DicomVisionServer      # macOS
    ...
```

The Client `npm run release:win` command builds this Server bundle and embeds it in the Windows desktop installer.

## Testing

```bash
uv run pytest
```
