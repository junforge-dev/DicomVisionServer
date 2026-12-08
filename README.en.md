# DicomVision Server

[简体中文](README.md) | [English](README.en.md)

DicomVision Server is the FastAPI + Socket.IO backend for DicomVision. It handles DICOM discovery, PACS query/retrieval, unwindowed numeric slice and volume delivery, MPR / CPR / 4D / VTK 3D rendering, PET/CT quantification and fusion, segmentation, measurements, physical QA, local AI supervision, and the PyInstaller backend bundle embedded by the desktop app.

## Architecture & Shared Kernel

The server serves as the authoritative execution layer for DICOM parsing, geometric reconstruction, view state, and compute-intensive analysis across Electron desktop, [Web/Desktop Client](https://github.com/junforge-dev/DicomVisionClient), and the native [iOS client](https://github.com/junforge-dev/DicomVisionIOS):

- **Shared Kernel (Isotome):** 23 core backend services run on the shared open-source [Isotome](https://github.com/junforge-dev/isotome) kernel (`isotome-core`, `isotome-ai`, `isotome-pacs`), keeping pixel codecs, MPR/CPR resampling, PET quantification, pseudocolor LUTs, NRRD/SR/GSPS, de-identification, MTF/FWHM/Water QA, PACS, and local AI verification aligned with [VoxPlane](https://github.com/junforge-dev/voxplane).
- **Hybrid Rendering & Numeric Delivery:** Streams unwindowed numeric slices (`/api/v1/view/slice`) and bounded LOD `volume-v1` payloads (`/api/v1/view/volume`) for Hybrid-Plane clients while enforcing `Remote frameId / dataVersion` contracts.
- **3D GPU Pipeline:** VTK-backed 3D Volume Rendering (VR) and Surface rendering with an optional isolated GPU render process, low-latency WebRTC interactive previews, and lossless settled WebP frames.
- **Safe Archive Ingestion:** Accepts DICOM files, directories, browser uploads, and ZIP / 7z / RAR archives while enforcing path-traversal, entry-count, unpacked-size, and compression-ratio limits before scanning.

## Ecosystem Repositories

- **Server:** [https://github.com/junforge-dev/DicomVisionServer](https://github.com/junforge-dev/DicomVisionServer)
- **Web / Electron Client:** [https://github.com/junforge-dev/DicomVisionClient](https://github.com/junforge-dev/DicomVisionClient)
- **iOS Client:** [https://github.com/junforge-dev/DicomVisionIOS](https://github.com/junforge-dev/DicomVisionIOS)
- **Shared Kernel:** [https://github.com/junforge-dev/isotome](https://github.com/junforge-dev/isotome)

## Capabilities

- **Loading & Metadata:** Load local folders, single files, browser uploads, ZIP/7z/RAR archives, and sample datasets; serve thumbnails, corner metadata, DICOM tags, series/instance indices, and view metadata.
- **PACS Integration:** DICOMweb (QIDO-RS / WADO-RS) and traditional DIMSE (`C-ECHO` / `C-FIND` / `C-GET`) queries and retrieval.
- **Multi-Mode Viewing & Reconstruction:** 2D, Compare, Layout, orthogonal and oblique MPR, MIP, curved planar reformation CPR (`/api/v1/view/cpr`), 3D VR / Surface, 4D phase playback, and PET/CT Fusion.
- **4D & Gated CT Consistency:** 4D MPR preserves the patient-space (LPS) point and plane orientation across phases without tissue tracking. A shared valid `FrameOfReferenceUID` allows differing origins, spacings, and slice counts when standardized volume axes agree and coverage holds; when all frame UIDs are absent, only identical grids switch. `Gated, n%` series also enforce matching acquisition UIDs, convolution kernels, and reconstruction algorithms across slices.
- **3D Controls:** Adaptive presets, Surface parameters, remove-bed masking, freeform clipping, camera reset, and mobile viewport fitting.
- **Quantitative Analysis & QA:** ROI metrics, point-source Bead MTF (preserving `mtf-fallback-background-incomplete` HTTP 422 semantics on Gaussian sidelobe fallback), wire Ramp FWHM, water phantom QA, and realtime hover/draft interactions.
- **Segmentation & Local AI:** MPR threshold segmentation, spherical VOIs, NRRD / DICOM SEG streams (`/api/v1/segmentation/*`), and managed local AI verification & job APIs (`/api/v1/ai/*`) for TotalSegmentator, MONAI lung nodules, and PyRadiomics.
- **DICOM Editing & Export:** Tag edits, batch jobs, selective DICOM metadata copies (pixel data and burned-in text remain unchanged), DICOM SR/GSPS, and workspace resource lifecycle endpoints (`/api/v1/workspace/*`).

## Product Screenshots

Screenshots are maintained in the companion Client repository:

| PET/CT Fusion | PET/CT manual registration |
| --- | --- |
| <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/pet_ct_fusion.png" alt="PET/CT Fusion" width="420"> | <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/pet_ct_fusion_registration.png" alt="PET/CT manual registration" width="420"> |

| MPR / oblique | Segmentation and VOI |
| --- | --- |
| <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/mpr_rotate.png" alt="MPR oblique rotation" width="420"> | <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/segmentation_voi.png" alt="Segmentation and VOI" width="420"> |

| 4D | MTF/FWHM |
| --- | --- |
| <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/4D.png" alt="4D phase playback" width="420"> | <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/mtf_fwhm_1.png" alt="MTF and FWHM" width="420"> |

| PACS Browser | Mobile PET/CT |
| --- | --- |
| <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/pacs_dicom_import_1.png" alt="PACS Browser" width="420"> | <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/mobile_pet_ct_fusion.png" alt="Mobile PET/CT Fusion" width="260"> |

## Quick Start

### Run Locally

```bash
uv sync
uv run python run.py
```

Default endpoints:

- **HTTP:** `http://127.0.0.1:8000`
- **Health:** `http://127.0.0.1:8000/health`
- **Socket.IO:** `http://127.0.0.1:8000/socket.io`
- **OpenAPI / ReDoc:** `http://127.0.0.1:8000/docs` and `/redoc` (set `EXPOSE_API_DOCS=true` in production if needed)

### Docker Deployment

The root [Dockerfile](Dockerfile) builds on `python:3.13-slim` with `git` (for fetching `isotome` dependencies during image build), `uv`, and `fonts-noto-cjk`, ready for deployment alongside `DicomVisionClient/deploy/docker-compose.yml`.

## Configuration & Environment Variables

PNG and DICOM Secondary Capture exports burn corner labels, measurements, and annotations into pixels on the backend. Rendering CJK text requires installed fonts on the **backend host/container** (for example Hiragino Sans GB on macOS, Microsoft YaHei on Windows, or Debian `fonts-noto-cjk` included in the Dockerfile). Missing glyph coverage returns HTTP 422 instead of substitution boxes.

Common environment variables (defined in `app/core/config.py`):

- **Server & Docs:** `APP_ENV` (`development` / `production`), `APP_HOST`, `APP_PORT`, `CORS_ORIGINS` (JSON array string), `EXPOSE_API_DOCS`, `LOG_LEVEL`
- **3D Rendering & Transport:** `VTK_RENDER_PROCESS_ENABLED` (isolated VTK GPU render process), `VTK_SHARED_MEMORY_MAX_BYTES` (default `1 GiB`), `DICOMVISION_3D_TRANSPORT` (`webp` or `webrtc`), `DICOMVISION_WEBRTC_VIDEO_CODEC`, `DICOMVISION_WEBRTC_VIDEO_BITRATE_BPS`, `DICOMVISION_WEBRTC_VIDEO_FPS`
- **Samples & Upload Limits:** `WEB_SAMPLE_DICOM_PATH`, `WEB_UPLOAD_DICOM_ROOT`, `WEB_UPLOAD_MAX_FILES`, `WEB_UPLOAD_MAX_BYTES`, `WEB_UPLOAD_MAX_ARCHIVE_ENTRIES`, `WEB_UPLOAD_MAX_ARCHIVE_UNCOMPRESSED_BYTES`, `WEB_UPLOAD_MAX_ARCHIVE_COMPRESSION_RATIO`, `WEB_UPLOAD_MAX_AGE_SECONDS`
- **PACS Cache:** `PACS_WADO_CACHE_ROOT`, `PACS_WADO_CACHE_MAX_AGE_SECONDS`, `PACS_WADO_CACHE_CLEANUP_INTERVAL_SECONDS`
- **Local AI Access & Limits:** `LOCAL_AI_PYTHON_PATH`, `LOCAL_AI_WEIGHTS_PATH`, `LOCAL_AI_CAPABILITY`, `LOCAL_AI_ALLOWED_ORIGINS`, `LOCAL_AI_TIMEOUT_SECONDS`

## Common API Endpoints

Base prefix: `/api/v1` (with `/health` at the root)

- `POST /dicom/loadFolder`, `POST /dicom/upload`, `POST /dicom/loadSample`, `POST /dicom/tags`
- `POST /pacs/dicomweb/studies`, `POST /pacs/dicomweb/series`, `POST /pacs/dimse/studies`, `POST /pacs/dimse/series`
- `POST /view/create`, `POST /view/slice`, `POST /view/volume`, `POST /view/cpr`, `POST /view/operation`, `POST /view/export`, `POST /view/setSize`, `POST /view/close`
- `POST /view/mtf/analyze`, `POST /view/qa/ramp/analyze`, `POST /view/qa/water/analyze`
- `GET /ai/capabilities`, `POST /ai/jobs`, `POST /segmentation/slice`, `GET /workspace/stats`

## Desktop PyInstaller Bundle & Self-Test

Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build-desktop-bundle.ps1
```

Cross-platform Python script (macOS / Windows):

```bash
python3 scripts/build_desktop_bundle.py
```

Both scripts collect `vtk`, `pyjpegls`, `python-gdcm`, and the `isotome_core`, `isotome_ai`, and `isotome_pacs` submodules into `dist/DicomVisionServer/`. Run `--self-test` to verify bundled pixel codecs and all three `isotome_*` kernel packages:

```bash
# Source environment check
uv run python desktop_entry.py --self-test

# Frozen bundle check (DicomVisionServer.exe --self-test on Windows)
./dist/DicomVisionServer/DicomVisionServer --self-test
```

## VTK Render Diagnostics & Benchmark

On macOS, 3D VTK rendering runs in a dedicated GPU subprocess by default, logging OpenGL vendor/renderer, VTK mapper mode, and software-renderer detection on startup.

```bash
# Synthetic volume benchmark
uv run python scripts/benchmark_vtk_render.py --process --iterations 8

# Benchmark against a DICOM directory
uv run python scripts/benchmark_vtk_render.py --process --dicom-path /path/to/dicom
```

In WebRTC mode, interactive 3D previews stream over the low-latency video track and settle to a lossless WebP final frame.

## Testing

```bash
uv run pytest
```
