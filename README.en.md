# DicomVision Server

[简体中文](README.md) | [English](README.en.md)

**3.6.1 release candidate** pairs with Client 3.6.1. Upgrade the server, its kernel dependencies and the bundled desktop service before switching the client and [production origin settings](#browser-origins-in-production). The Windows archive and checksums on the [3.6.0 prerelease page](https://github.com/junforge-dev/DicomVisionClient/releases/tag/v3.6.0) apply only to 3.6.0.

DICOMweb query and retrieval endpoints must share one origin. Move credentials and URL query parameters to supported authentication fields or a same-origin gateway. Select the study and series again to check patient identity, issuer and instance count. Older clients can omit the new fields.

For live exports, send the displayed image's `expectedFrameId` and verify the matching `X-DicomVision-Export-Frame-Id` response header before saving or sharing. On HTTP 409, wait for a new image. If the header is missing, check that the server has been upgraded. Keep using `exportFrameToken` for a frozen PNG and `clientSnapshot` for local rendering. Use one method per request.

Docker and Render use a generated 27-slice synthetic CT by default. The demo endpoint ignores legacy settings pointing to the repository’s old sample directory. For a source checkout, run `python scripts/create_demo.py generated-demo`. Set `WEB_SAMPLE_DICOM_PATH` only for a directory approved for demonstration.

**FastAPI + Socket.IO + VTK Medical Imaging Compute & Rendering Backend**

`Python >= 3.13` · `FastAPI + Socket.IO` · `VTK 9.6` · Shared Kernel [`Isotome b88b0eae`](https://github.com/junforge-dev/isotome/commit/b88b0eae208755e8f4b7f6fedc0ff0fcd7c9f32a) · Electron / Web / iOS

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
- **Hybrid rendering**. The matching Web client prefers `slice-v1` numeric slices and can fall back to server-rendered images by view. Building the client with `VITE_CLIENT_SLICE_RENDERING=0` selects server images. Both `POST /api/v1/view/slice` and the bounded `POST /api/v1/view/volume` API remain available. Standard 3D uses server-side VTK with WebP by default. WebRTC requires opt-in.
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

### HTJ2K decoding in development builds

The backend decodes [complete HTJ2K frames](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_10.18.html) through Isotome 0.2.1. It reads lossless `.201`, lossless RPCL `.202`, and unrestricted `.203`. Supported single-frame series work with thumbnails, calibrated numeric slices, remote rendering and, for regular grids, MPR. The viewer still rejects unsupported multiframe objects. Encoding, automatic transcoding and progressive byte-range decoding are outside this implementation.

- Compatibility checks report `htj2k-lossy-possible` for `.203`. This syntax permits lossless and lossy coding. Check the source compression history.
- WADO checks study, series and instance identity. Only HTTP 406 triggers one retry restricted to `.201` and `.202`. Partial responses fail the import.
- DIMSE C-GET can receive all three representations of classic CT or MR in one association. For classic PET the peer selects one HTJ2K syntax per association. Mismatched identities, duplicates and incomplete transfers fail the import.

Update the backend environment and the bundled desktop service together. Run `--self-test` to verify actual decoding. The `htj2kMaxAbsErrors` field describes only the bundled synthetic fixtures.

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

### Remote measurements and structured exports

Remote bitmap matrices use (0, 0) at the first sample center. Apply `imageToCanvasMatrix` to an image point, then divide by bitmap width and height for drawing and crosshair coordinates. For pointer events measured from the canvas edges, convert to bitmap pixels and subtract half a canvas pixel on each axis before normalizing. Reverse this step to position overlays. Deltas and numeric patient-space coordinates keep their existing conventions.

- On a final bitmap with `supportsFrameCheck: true`, capture the displayed `frameId` at pointer down. Use it as `expectedFrameId` throughout a measurement, annotation or MTF request. Verify the returned `frameId`. On `displayed-frame-changed`, discard the draft and wait for a new image. Never measure on fast previews. Older clients may omit this field, in which case the server cannot check which image the client is displaying.
- A PET/CT group honors an explicit `fusionManualRegistration: false` by retaining the current transform and rejecting further drags. After enabling registration, begin with `start` and retain the same pane, tool and interaction ID throughout the gesture. Loading, saving and resetting remain independent commands.
- Check `supportsSourceGeometryExport` on the remote bitmap or in numeric frame `metadata` before structured export. Original-image SR uses source coordinates. GSPS requires an original grayscale Stack. Remote MPR SR accepts only non-projection freeform contours with patient coordinates. MPR reports reference the source images of the selected phase. Numeric fusion SR requires a single axial CT or PET layer with valid patient geometry. Use PNG or DICOM Secondary Capture for other fusion panes, projections and 3D views. Secondary Capture retains patient information and may include identifying text in the pixels.

## Running & Deployment

### Local Development

```bash
uv sync --frozen
APP_HOST=127.0.0.1 uv run --frozen python run.py
```

The command above binds to loopback. With no settings, `run.py` uses `APP_ENV=development` and listens on `0.0.0.0:8000`. Check `/health` and use `/docs` during development. Production disables the API documentation by default.

Use a single Uvicorn worker behind the reverse proxy. Route `/health`, `/api/` and `/socket.io/` with WebSocket upgrades to the same `app.main:app` process. It holds workspace and view state in memory.

```bash
uv sync --frozen --no-dev
APP_ENV=production uv run --frozen --no-dev uvicorn app.main:app --host 127.0.0.1 --port 8000 --ws-ping-timeout 65
```

Both Compare panes share a connection with the heartbeat. To allow two 512 × 512 floating-point images to arrive over a slow link, the server sends a ping every 25 seconds and allows 60 seconds for a reply. Pass `--ws-ping-timeout 65` when starting Uvicorn directly. Set the reverse proxy idle timeout above 85 seconds. An explicit close still notifies the client immediately. A silent outage can take about 85 seconds to trigger browser reconnection.

### Docker Deployment

For `.github/workflows/deploy-web.yml`, set `JDCLOUD_DEPLOY_HOST`, `JDCLOUD_PUBLIC_ORIGIN` and SSH authentication in both repositories. Set any previously implicit destination explicitly before upgrading. Set `JDCLOUD_WEB_BROWSER_ORIGIN` to the actual browser origin when the UI and API are on different sites, or when using `same-origin` behind a TLS terminator that forwards only HTTP. See `deploy/README.md` in the client repository. Missing destinations stop the workflow before upload.

Use an empty, dedicated directory for a new Actions site. Keep the existing update procedure for Git checkouts and custom Compose deployments. Confirm the original project name, the actual mount at `/data`, upload limits and retention settings before switching versions.

The paired upload requires `deploy/apply-upload.sh` and `deploy/check-site-settings.sh` from the client repository. Keep data and local edits outside the managed source folders. A failed deployment attempts to restore the previous source pair. If `.dicomvision-upload/pending` remains, check the logs and saved copies before retrying. Verify the running containers, volumes, and `/health` independently.

The root [Dockerfile](Dockerfile) uses `python:3.13-slim`. Its build stage exports the locked dependencies with `uv` and fetches Isotome through Git. The runtime image includes a Python environment and `fonts-noto-cjk`, then starts Uvicorn directly. When using `DicomVisionClient/deploy/docker-compose.yml`, check the Web build mode and the sample directory. The container generates its demo under `/app/generated-demo`.

> **CJK Font Requirement:** PNG and DICOM Secondary Capture exports burn corner labels, measurements, and annotations into pixels on the backend. CJK text requires installed fonts on the **backend host/container** (Hiragino Sans GB on macOS, Microsoft YaHei on Windows, or `fonts-noto-cjk` on Debian/Ubuntu). Missing glyph coverage returns HTTP `422` instead of rendering substitution boxes.

## Configuration & Environment Variables

All settings are defined in [app/core/config.py](app/core/config.py):

| Category | Environment Variables | Purpose |
| --- | --- | --- |
| **Core Server** | `APP_ENV`, `APP_HOST`, `APP_PORT`, `CORS_ORIGINS`, `EXPOSE_API_DOCS`, `LOG_LEVEL` | Runtime mode (`development`/`production`), bind address, JSON-array `CORS_ORIGINS`, and OpenAPI exposure. |
| **3D & GPU** | `VTK_RENDER_PROCESS_ENABLED`, `VTK_SHARED_MEMORY_MAX_BYTES`, `DICOMVISION_3D_TRANSPORT`, `DICOMVISION_WEBRTC_VIDEO_CODEC`, `DICOMVISION_WEBRTC_VIDEO_BITRATE_BPS`, `DICOMVISION_WEBRTC_VIDEO_FPS` | Dedicated GPU render subprocess, shared-memory cap (`1 GiB` default), 3D frame transport (`webp` / `webrtc`), and WebRTC encoding settings. |
| **Web data sources** | `WEB_SERVER_FOLDERS_ENABLED`, `WEB_PACS_ENABLED` | The container and hosted templates disable server paths and PACS by default. Upload and sample data remain available. The desktop and standalone service keep both sources enabled. |
| **Samples & Uploads** | `WEB_SAMPLE_DICOM_PATH`, `WEB_UPLOAD_DICOM_ROOT`, `WEB_UPLOAD_MAX_FILES`, `WEB_UPLOAD_MAX_BYTES`, `WEB_UPLOAD_MAX_ARCHIVE_ENTRIES`, `WEB_UPLOAD_MAX_ARCHIVE_UNCOMPRESSED_BYTES`, `WEB_UPLOAD_MAX_ARCHIVE_COMPRESSION_RATIO`, `WEB_UPLOAD_MAX_AGE_SECONDS` | Server sample path, upload temp root, file/byte quotas, and archive extraction safety bounds. |
| **PACS Cache** | `PACS_WADO_CACHE_ROOT`, `PACS_WADO_CACHE_MAX_AGE_SECONDS`, `PACS_WADO_CACHE_CLEANUP_INTERVAL_SECONDS` | PACS download cache root, TTL, and cleanup interval. |
| **Local AI** | `LOCAL_AI_PYTHON_PATH`, `LOCAL_AI_WEIGHTS_PATH`, `LOCAL_AI_CAPABILITY`, `LOCAL_AI_ALLOWED_ORIGINS`, `LOCAL_AI_TIMEOUT_SECONDS` | Local AI interpreter/weights paths, capability token, origin allowlist, and execution timeouts. |

### Browser origins in production

Upgrade the server before enabling the new [.env.web.production](.env.web.production). The template uses `CORS_ORIGINS=["same-origin"]` to check the browser's scheme, host and port for HTTP and Socket.IO. Preserve the public Host and any non-default port at the reverse proxy. When TLS terminates upstream, make sure the application receives the correct scheme from a trusted proxy or add the public HTTPS origin explicitly, for example `["same-origin","https://viewer.example.org"]`. Omit paths and trailing slashes.

The server reads `.env` from the working directory. Load other templates explicitly through your deployment tool. With `APP_ENV=production` or `prod`, an omitted `CORS_ORIGINS` selects the same-origin policy. **Configure the browser origin before upgrading an existing split deployment.** Explicit values take precedence, including an old `["*"]` override. Do not mix a wildcard and `same-origin` in one list. Development keeps its wildcard default.

In production, a list of URLs without `same-origin` requires an exact match for HTTP and Socket.IO requests that send Origin. Add `same-origin` if the same site also needs access. An explicit empty list `[]` logs a startup warning and rejects all requests that send Origin. Native clients can omit Origin. Enforce authentication and authorization at the production gateway.

The default same-origin policy rejects `Origin: null`. The bundled Electron launcher allows its local file page only on loopback with the shell's explicit file-origin setting and no configured origin list. Other opaque origins can also send `null`. On WebSocket upgrades only, the same-origin policy also accepts native apps' `ws://` or `wss://` origins when the connection scheme, host and port match.

For rollback, save work before stopping the service. Restore the matching 3.6.0 server, lockfile, browser build and configuration together. Run `uv sync --frozen --no-dev` in the restored source tree. Use explicit browser origins with 3.6.0, which treats `same-origin` as a literal. Verify the upload destination, HTTP, WebSocket and actual slice changes before reopening the site. A restart discards in-memory views.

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
