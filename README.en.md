# DicomVision Server

[简体中文](README.md) | [English](README.en.md)

**3.6.0 prerelease** pairs with [Client 3.6.0](https://github.com/junforge-dev/DicomVisionClient/releases/tag/v3.6.0). The Windows server ZIP and checksums are on that download page. The release adds standard DICOM SEG editing endpoints and fixes cross-patient references and missing multi-image GSPS annotations.

Docker and Render use a generated 27-slice synthetic CT by default. The demo endpoint ignores legacy settings pointing to the repository’s old sample directory. For a source checkout, run `python scripts/create_demo.py generated-demo`. Set `WEB_SAMPLE_DICOM_PATH` only for a directory approved for demonstration.

**FastAPI + Socket.IO + VTK Medical Imaging Compute & Rendering Backend**

`Python >= 3.13` · `FastAPI + Socket.IO` · `VTK 9.6` · Shared Kernel [`Isotome 17cc5d9`](https://github.com/junforge-dev/isotome/commit/17cc5d91987b4c8578941d5e3e3d7f24460292b4) · Electron / Web / iOS

DicomVision Server is the execution and rendering backend for DicomVision. It handles DICOM discovery and decoding, PACS query/retrieval, unwindowed numeric slice and volume delivery, MPR / CPR / 4D / VTK 3D rendering, PET/CT quantification and fusion, segmentation, measurements, physical QA, and managed local AI jobs over a unified REST + Socket.IO interface.

## Ecosystem Repositories

- **Server:** [junforge-dev/DicomVisionServer](https://github.com/junforge-dev/DicomVisionServer)
- **Web / Electron Client:** [junforge-dev/DicomVisionClient](https://github.com/junforge-dev/DicomVisionClient)
- **Native iOS Client:** [junforge-dev/DicomVisionIOS](https://github.com/junforge-dev/DicomVisionIOS)
- **Shared Medical Imaging Kernel:** [junforge-dev/isotome](https://github.com/junforge-dev/isotome)
- **Native Desktop Workstation:** [junforge-dev/voxplane](https://github.com/junforge-dev/voxplane)

## Architecture

```mermaid
flowchart LR
    C1["DicomVisionClient (Electron / Web)"] --> T["REST /api/v1 & Socket.IO"]
    C2["DicomVisionIOS (SwiftUI / Metal)"] --> T
    T --> S["DicomVisionServer (FastAPI + Registry + View Ops)"]
    S --> V["VTK GPU Subprocess (VR / Surface / WebRTC / WebP)"]
    S --> A["Local AI Supervisor (TotalSegmentator / MONAI / PyRadiomics)"]
    S --> K1["isotome-core (Codecs / LPS Geometry / QA / Export)"]
    S --> K2["isotome-pacs (DICOMweb / DIMSE)"]
    A --> K3["isotome-ai (Preflight / Process Bridges / Radiomics)"]
```

- **Unified Open-Source Kernel (`Isotome`):** 23 core backend services delegate directly to [`junforge-dev/isotome`](https://github.com/junforge-dev/isotome) (`isotome-core`, `isotome-ai`, `isotome-pacs`), sharing a single source of truth with [VoxPlane](https://github.com/junforge-dev/voxplane) for codecs, LPS geometry, MPR/CPR reslicing, PET quantification, physical QA, and AI validation.
- **Hybrid Rendering Data Plane:** Streams unwindowed numeric planes (`POST /api/v1/view/slice`) and bounded LOD `volume-v1` volumes (`POST /api/v1/view/volume`) to Hybrid-Plane clients (WebGL2/Canvas and iOS Metal) while enforcing `Remote frameId / dataVersion` contracts.
- **Dedicated VTK GPU Pipeline:** Runs VTK 3D Volume Rendering (VR) and Surface rendering in an isolated GPU render subprocess by default on macOS, delivering low-latency WebRTC video previews during interaction and lossless WebP final frames when settled.
- **Archive Safety Limits:** Accepts DICOM files, folders, browser uploads, and ZIP / 7z / RAR archives while enforcing path-traversal, max-entry, unpacked-byte, and compression-ratio limits before ingestion.

## Capabilities

| Domain | Server Capabilities |
| --- | --- |
| **Ingestion & Codecs** | Local folders, single files, browser uploads, and ZIP/7z/RAR archives; `pydicom`, `python-gdcm`, `pyjpegls`, and `pylibjpeg` / `openjpeg` pixel decoding; thumbnails, corner overlays, DICOM tags, and series/instance indices. |
| **PACS Integration** | DICOMweb (`QIDO-RS` / `WADO-RS`) and traditional DIMSE (`C-ECHO` / `C-FIND` / `C-GET`) connectivity tests, queries, and cached series retrieval. |
| **2D / MPR / CPR / 4D** | 2D, Compare, Layout, orthogonal and oblique MPR, MIP, curved planar reformation CPR (`/api/v1/view/cpr`), and synchronized multi-phase 4D playback. |
| **3D Visualization** | VTK VR and Surface rendering with adaptive presets (AAA/CT/CTA/MR/CBCT), remove-bed masking, freeform clipping, camera reset, mobile viewport fitting, and WebP / WebRTC transport. |
| **PET/CT Fusion** | Quantitative `SUVbw`, `SUVbsa`, `SUL`, `kBq/ml`, and `%ID/g` evaluation, fused slice rendering, manual rigid registration, and transform persistence. |
| **Quantitative QA & Metrics** | Live hover/draft ROI metrics, point-source Bead MTF (preserving `mtf-fallback-background-incomplete` HTTP 422 semantics on Gaussian sidelobe fallback), wire Ramp FWHM, and CT water phantom QA (CT number, noise, uniformity, external air). |
| **Segmentation & Local AI** | MPR threshold segmentation, spherical VOIs, workspace-scoped binary DICOM SEG source matching, editing and export (`/api/v1/dicom/seg/{seriesId}/*`), NRRD worker exchange and DicomVision mask archive import/export (`/api/v1/segmentation/*`), and managed local TotalSegmentator, MONAI lung nodule, and PyRadiomics endpoints (`/api/v1/ai/*`). |
| **DICOM Editing & Export** | VR-aware single/batch tag editing, selective DICOM metadata copies (pixels and burned-in text remain untouched), DICOM SR/GSPS import & export, and anonymous workspace lifecycle endpoints (`/api/v1/workspace/*`). |

### 4D MPR & Gated CT Invariants

- **Patient Space (LPS):** 4D MPR preserves the patient-space coordinate and plane orientation across phases without deformable tissue tracking. Each phase must independently satisfy MPR geometry requirements. A shared valid `FrameOfReferenceUID` allows differing origins, pixel spacings, and slice counts when standardized volume axes agree and coverage holds; when all frame UIDs are absent, only identical source grids switch.
- **`Gated, n%` Consistency:** CT series grouped by `Gated, n%` aggregate acquisition UIDs, convolution kernels, and reconstruction algorithms across slices and reject conflicting series even when descriptions or grids match. Acquisition and content timestamps alone never override conflicting identifiers.

## API Surface Reference

Health check is served at `/health`; all application endpoints are mounted under `/api/v1` (`/docs` and `/redoc` are enabled in development and gated by `EXPOSE_API_DOCS` in production):

| Group | Prefix | Key Endpoints |
| --- | --- | --- |
| **Health & Indexing** | `/` · `/api/v1` | `GET /health` · `POST /frame-indices` |
| **DICOM & Ingestion** | `/api/v1/dicom` | `POST /loadFolder` · `POST /upload` · `POST /loadSample` · `POST /tags` |
| **PACS** | `/api/v1/pacs` | `POST /dicomweb/{test,studies,series,seriesPreview}` · `POST /dimse/{test,studies,series}` |
| **Views & Transport** | `/api/v1/view` | `POST /create` · `POST /slice` · `POST /volume` · `POST /cpr` · `POST /operation` · `POST /setSize` · `POST /export` · `POST /close` |
| **Physical QA** | `/api/v1/view` | `POST /mtf/analyze` · `POST /qa/ramp/analyze` · `POST /qa/water/analyze` |
| **Segmentation & AI** | `/api/v1/segmentation` · `/api/v1/ai` | `POST /segmentation/{slice,stroke,style,statistics,radiomics,nodules}` · `GET /ai/capabilities` · `POST /ai/jobs` |
| **Workspace** | `/api/v1/workspace` | `POST /source-identities` · `GET /stats` · `POST /release` |
| **Realtime Channel** | `/socket.io` | Frame pushes, `view ack`, progress events, error events, 4D clock sync, and multi-client state |

## Running & Deployment

### Local Development

```bash
uv sync
uv run python run.py
```

Default endpoints: `http://127.0.0.1:8000` (`/docs`, `/socket.io`, `/health`).

### Docker Deployment

The root [Dockerfile](Dockerfile) builds on `python:3.13-slim` with `git` (for pulling `junforge-dev/isotome` during image build), `uv`, and `fonts-noto-cjk`, designed to run alongside `DicomVisionClient/deploy/docker-compose.yml`.

> **CJK Font Requirement:** PNG and DICOM Secondary Capture exports burn corner labels, measurements, and annotations into pixels on the backend. CJK text requires installed fonts on the **backend host/container** (Hiragino Sans GB on macOS, Microsoft YaHei on Windows, or `fonts-noto-cjk` on Debian/Ubuntu). Missing glyph coverage returns HTTP `422` instead of rendering substitution boxes.

## Configuration & Environment Variables

All settings are defined in [app/core/config.py](app/core/config.py):

| Category | Environment Variables | Purpose |
| --- | --- | --- |
| **Core Server** | `APP_ENV`, `APP_HOST`, `APP_PORT`, `CORS_ORIGINS`, `EXPOSE_API_DOCS`, `LOG_LEVEL` | Runtime mode (`development`/`production`), bind address, JSON-array `CORS_ORIGINS`, and OpenAPI exposure. |
| **3D & GPU** | `VTK_RENDER_PROCESS_ENABLED`, `VTK_SHARED_MEMORY_MAX_BYTES`, `DICOMVISION_3D_TRANSPORT`, `DICOMVISION_WEBRTC_VIDEO_CODEC`, `DICOMVISION_WEBRTC_VIDEO_BITRATE_BPS`, `DICOMVISION_WEBRTC_VIDEO_FPS` | Dedicated GPU render subprocess, shared-memory cap (`1 GiB` default), 3D frame transport (`webp` / `webrtc`), and WebRTC encoding settings. |
| **Samples & Uploads** | `WEB_SAMPLE_DICOM_PATH`, `WEB_UPLOAD_DICOM_ROOT`, `WEB_UPLOAD_MAX_FILES`, `WEB_UPLOAD_MAX_BYTES`, `WEB_UPLOAD_MAX_ARCHIVE_ENTRIES`, `WEB_UPLOAD_MAX_ARCHIVE_UNCOMPRESSED_BYTES`, `WEB_UPLOAD_MAX_ARCHIVE_COMPRESSION_RATIO`, `WEB_UPLOAD_MAX_AGE_SECONDS` | Server sample path, upload temp root, file/byte quotas, and archive extraction safety bounds. |
| **PACS Cache** | `PACS_WADO_CACHE_ROOT`, `PACS_WADO_CACHE_MAX_AGE_SECONDS`, `PACS_WADO_CACHE_CLEANUP_INTERVAL_SECONDS` | PACS download cache root, TTL, and cleanup interval. |
| **Local AI** | `LOCAL_AI_PYTHON_PATH`, `LOCAL_AI_WEIGHTS_PATH`, `LOCAL_AI_CAPABILITY`, `LOCAL_AI_ALLOWED_ORIGINS`, `LOCAL_AI_TIMEOUT_SECONDS` | Local AI interpreter/weights paths, capability token, origin allowlist, and execution timeouts. |

## Desktop PyInstaller Bundle & Self-Test

Build the standalone backend directory embedded in desktop installers (automatically collecting `vtk`, `pyjpegls`, `python-gdcm`, and the `isotome_core`, `isotome_ai`, and `isotome_pacs` submodules):

```bash
# macOS / Linux / cross-platform
python3 scripts/build_desktop_bundle.py
```

```powershell
# Windows x64
powershell -ExecutionPolicy Bypass -File .\scripts\build-desktop-bundle.ps1
```

Run `--self-test` to verify bundled pixel codecs and all three `isotome_*` kernel packages:

```bash
# Source environment check
uv run python desktop_entry.py --self-test

# Frozen bundle check (DicomVisionServer.exe --self-test on Windows)
./dist/DicomVisionServer/DicomVisionServer --self-test
```

## VTK Render Diagnostics & Benchmark

Startup logs record OpenGL vendor/renderer, VTK mapper mode, and whether a software renderer is active. Benchmark render, readback, WebP encoding, and local delivery timing with:

```bash
# Synthetic volume benchmark
uv run python scripts/benchmark_vtk_render.py --process --iterations 8

# Benchmark against a DICOM folder
uv run python scripts/benchmark_vtk_render.py --process --dicom-path /path/to/dicom
```

## Testing

```bash
uv run pytest
```

<details>
<summary>Product Screenshots (maintained in DicomVisionClient)</summary>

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

</details>
