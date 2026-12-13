# DicomVision Server

[简体中文](README.md) | [English](README.en.md)

**3.6.0 预发布版**与 [Client 3.6.0](https://github.com/junforge-dev/DicomVisionClient/releases/tag/v3.6.0) 配套。Windows 服务端压缩包与校验和在同一下载页。新增标准 DICOM SEG 编辑接口，修复跨患者引用和多图 GSPS 标注遗漏。

Docker 和 Render 默认使用自动生成的 27 层合成 CT。演示接口会忽略指向仓库历史样例目录的旧配置。源码运行时可执行 `python scripts/create_demo.py generated-demo` 生成示例。需要自定义时，设置 `WEB_SAMPLE_DICOM_PATH` 指向获准展示的目录。

**面向多端 DICOM 医学影像工作站的 FastAPI + Socket.IO + VTK 后端计算与渲染引擎**

`Python >= 3.13` · `FastAPI + Socket.IO` · `VTK 9.6` · 共享内核 [`Isotome 17cc5d9`](https://github.com/junforge-dev/isotome/commit/17cc5d91987b4c8578941d5e3e3d7f24460292b4) · 支持 Electron / Web / iOS

DicomVision Server 是 DicomVision 的核心服务层，承担 DICOM 解析发现、PACS 查询拉取、未加窗数值切片及体数据传输、MPR / CPR / 4D / VTK 3D 渲染、PET/CT 定量融合、分割、测量、物理 QA 与本地 AI 调度，并通过同一套 REST + Socket.IO 协议向桌面端、浏览器端与移动端提供一致状态。

## 生态仓库

- **后端服务**：[junforge-dev/DicomVisionServer](https://github.com/junforge-dev/DicomVisionServer)
- **Web / Electron 客户端**：[junforge-dev/DicomVisionClient](https://github.com/junforge-dev/DicomVisionClient)
- **原生 iOS 客户端**：[junforge-dev/DicomVisionIOS](https://github.com/junforge-dev/DicomVisionIOS)
- **共享医学影像内核**：[junforge-dev/isotome](https://github.com/junforge-dev/isotome)
- **同源原生桌面工作站**：[junforge-dev/voxplane](https://github.com/junforge-dev/voxplane)

## 系统架构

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

- **统一开源内核（`Isotome`）**：23 项核心后端服务已迁移至 [`junforge-dev/isotome`](https://github.com/junforge-dev/isotome)（`isotome-core`、`isotome-ai`、`isotome-pacs`），与 [VoxPlane](https://github.com/junforge-dev/voxplane) 保持单真值源，确保编解码、LPS 空间几何、MPR/CPR 重采样、PET 定量、物理 QA 与 AI 校验口径完全一致。
- **混合渲染数据面**：向 Hybrid-Plane 客户端（WebGL2 / Canvas 与 iOS Metal）流式下发未加窗数值切片（`POST /api/v1/view/slice`）与受边界/LOD 约束的 `volume-v1` 体数据（`POST /api/v1/view/volume`），并执行 `Remote frameId / dataVersion` 契约校验。
- **独立 VTK GPU 渲染管线**：支持 3D 体绘制（VR）与表面绘制（Surface），macOS 默认在独立 GPU 子进程中执行渲染；支持交互阶段 WebRTC 低延迟视频预览，操作稳定后覆盖无损 WebP 最终帧。
- **压缩包安全边界**：支持 DICOM 文件、文件夹、Web 上传及 ZIP / 7z / RAR 压缩包；扫描前在临时隔离目录强制执行路径穿越检查、最大文件条目数、最大解压体积与最大压缩比限制。

## 核心能力

| 能力域 | 服务端实现 |
| --- | --- |
| **影像导入与编解码** | 本地文件夹、单文件、Web 上传与 ZIP/7z/RAR 压缩包；支持 `pydicom`、`python-gdcm`、`pyjpegls`、`pylibjpeg` / `openjpeg` 像素解码；提供缩略图、角标、Tag 与序列/实例索引。 |
| **PACS 接入** | DICOMweb（`QIDO-RS` / `WADO-RS`）与传统 DIMSE（`C-ECHO` / `C-FIND` / `C-GET`）测试、查询与序列拉取，内置服务端下载缓存管理。 |
| **2D / MPR / CPR / 4D** | 2D、Compare、Layout、正交与斜切 MPR、MIP、曲面重建 CPR（`/api/v1/view/cpr`）以及多时相 4D 相位播放与同步。 |
| **3D 可视化** | VTK 体渲染与 Surface 渲染，支持自适应模板（AAA/CT/CTA/MR/CBCT）、去床板、自由裁剪、相机重置、移动端视口适配与 WebP/WebRTC 双传输。 |
| **PET/CT 定量与融合** | PET `SUVbw` / `SUVbsa` / `SUL` / `kBq/ml` / `%ID/g` 定量计算、融合切面渲染、手动刚性配准与配准保存。 |
| **定量 QA 与测量** | 实时 hover/draft 测量指标、点源 Bead MTF（高斯负旁瓣回退 Tukey 且背景不足时保留 `mtf-fallback-background-incomplete` HTTP 422 语义）、斜坡线 Ramp FWHM、水模 CT 值/噪声/均匀性与外部空气 QA。 |
| **分割与本地 AI** | MPR 阈值分割、球形 VOI、工作区内标准二值 SEG 的源序列匹配、编辑与导出（`/api/v1/dicom/seg/{seriesId}/*`），AI 工作进程的 NRRD 交换、DicomVision 蒙版归档导入与导出（`/api/v1/segmentation/*`），以及本地 TotalSegmentator、MONAI 肺结节与 PyRadiomics 组学进程调度与边界校验（`/api/v1/ai/*`）。 |
| **DICOM 编辑与导出** | VR 感知单条/批量 Tag 编辑、选择性元数据拷贝（不改动像素，不擦除烧录文字）、DICOM SR/GSPS 导出与导入、工作区生命周期接口（`/api/v1/workspace/*`）。 |

### 4D MPR 与门控 CT 一致性规则

- **患者空间（LPS）**：4D MPR 切相时严格保持患者空间坐标与切面方向（不进行随呼吸形变的组织追踪）。各时相须单独满足 MPR 重建条件；同一有效 `FrameOfReferenceUID` 下允许原点、像素间距与层数不同（前提是标准化体轴方向一致且目标体覆盖当前位置）；全部缺失参考系 UID 时仅保留同网格索引切换。
- **`Gated, n%` 序列分组**：以 `Gated, n%` 关联的 CT 会跨所有切片汇总采集 UID、卷积核与重建算法，存在冲突时不因描述或网格一致而强行合组；采集时间与内容时间不作为独立相位分组依据。

## API 接口总览

根路径提供 `/health`，业务接口统一挂载于 `/api/v1`（开发模式默认开放 `/docs` 与 `/redoc`，生产环境通过 `EXPOSE_API_DOCS` 控制）：

| 分组 | 前缀 | 核心端点 |
| --- | --- | --- |
| **健康与索引** | `/` · `/api/v1` | `GET /health` · `POST /frame-indices` |
| **DICOM 与导入** | `/api/v1/dicom` | `POST /loadFolder` · `POST /upload` · `POST /loadSample` · `POST /tags` |
| **PACS** | `/api/v1/pacs` | `POST /dicomweb/{test,studies,series,seriesPreview}` · `POST /dimse/{test,studies,series}` |
| **视图与传输** | `/api/v1/view` | `POST /create` · `POST /slice` · `POST /volume` · `POST /cpr` · `POST /operation` · `POST /setSize` · `POST /export` · `POST /close` |
| **物理 QA** | `/api/v1/view` | `POST /mtf/analyze` · `POST /qa/ramp/analyze` · `POST /qa/water/analyze` |
| **分割与 AI** | `/api/v1/segmentation` · `/api/v1/ai` | `POST /segmentation/{slice,stroke,style,statistics,radiomics,nodules}` · `GET /ai/capabilities` · `POST /ai/jobs` |
| **工作区** | `/api/v1/workspace` | `POST /source-identities` · `GET /stats` · `POST /release` |
| **实时通道** | `/socket.io` | 视图帧推送、`view ack`、进度事件、错误事件、4D 播放时钟与多端协同 |

## 运行与部署

### 本地开发启动

```bash
uv sync
uv run python run.py
```

默认监听：`http://127.0.0.1:8000`（OpenAPI：`/docs`，Socket.IO：`/socket.io`，健康检查：`/health`）。

### Docker 容器部署

根目录 [Dockerfile](Dockerfile) 基于 `python:3.13-slim`，已内置 `git`（支持构建阶段从 GitHub 拉取 `junforge-dev/isotome` 依赖）、`uv` 与中文字体包 `fonts-noto-cjk`，可配合 `DicomVisionClient/deploy/docker-compose.yml` 一键构建部署。

> **中文字体提示**：PNG 与 DICOM Secondary Capture 的角标、测量及注释文本由服务端渲染写入像素。若导出包含中文，后端宿主机或容器必须安装中文字体（macOS：冬青黑体简体；Windows：微软雅黑；Debian/Ubuntu：`fonts-noto-cjk`）。缺少可用字体时导出返回 HTTP `422`，不会渲染方框替代文字。

## 环境变量配置

全部配置项定义于 [app/core/config.py](app/core/config.py)：

| 分类 | 环境变量 | 说明 |
| --- | --- | --- |
| **基础服务** | `APP_ENV`, `APP_HOST`, `APP_PORT`, `CORS_ORIGINS`, `EXPOSE_API_DOCS`, `LOG_LEVEL` | 运行模式（`development`/`production`）、监听地址、`CORS_ORIGINS`（JSON 数组字符串）与 API 文档开关。 |
| **3D 与 GPU** | `VTK_RENDER_PROCESS_ENABLED`, `VTK_SHARED_MEMORY_MAX_BYTES`, `DICOMVISION_3D_TRANSPORT`, `DICOMVISION_WEBRTC_VIDEO_CODEC`, `DICOMVISION_WEBRTC_VIDEO_BITRATE_BPS`, `DICOMVISION_WEBRTC_VIDEO_FPS` | 独立 GPU 渲染进程、共享内存上限（默认 `1 GiB`）、3D 传输模式（`webp` / `webrtc`）与视频码率/帧率参数。 |
| **样例与上传** | `WEB_SAMPLE_DICOM_PATH`, `WEB_UPLOAD_DICOM_ROOT`, `WEB_UPLOAD_MAX_FILES`, `WEB_UPLOAD_MAX_BYTES`, `WEB_UPLOAD_MAX_ARCHIVE_ENTRIES`, `WEB_UPLOAD_MAX_ARCHIVE_UNCOMPRESSED_BYTES`, `WEB_UPLOAD_MAX_ARCHIVE_COMPRESSION_RATIO`, `WEB_UPLOAD_MAX_AGE_SECONDS` | Web 示例数据路径、上传临时目录、文件/体积配额及压缩包安全限制。 |
| **PACS 缓存** | `PACS_WADO_CACHE_ROOT`, `PACS_WADO_CACHE_MAX_AGE_SECONDS`, `PACS_WADO_CACHE_CLEANUP_INTERVAL_SECONDS` | PACS 拉取缓存根目录、过期保留时长与清理周期。 |
| **本地 AI** | `LOCAL_AI_PYTHON_PATH`, `LOCAL_AI_WEIGHTS_PATH`, `LOCAL_AI_CAPABILITY`, `LOCAL_AI_ALLOWED_ORIGINS`, `LOCAL_AI_TIMEOUT_SECONDS` | 本地推理 Python / 权重路径、桌面访问凭证（capability token）、来源白名单与超时限制。 |

## 桌面端 PyInstaller 打包与自检

构建供 Electron 桌面安装包内置的独立后端目录（自动收集 `vtk`、`pyjpegls`、`python-gdcm` 以及 `isotome_core`、`isotome_ai`、`isotome_pacs` 子模块）：

```bash
# macOS / Linux / 跨平台入口
python3 scripts/build_desktop_bundle.py
```

```powershell
# Windows x64 入口
powershell -ExecutionPolicy Bypass -File .\scripts\build-desktop-bundle.ps1
```

通过 `--self-test` 校验像素编解码器及三大 `isotome_*` 内核模块可导入性：

```bash
# 源码环境自检
uv run python desktop_entry.py --self-test

# 冻结打包产物自检（Windows 为 DicomVisionServer.exe --self-test）
./dist/DicomVisionServer/DicomVisionServer --self-test
```

## VTK 渲染诊断与性能基准

服务启动日志会自动输出 OpenGL vendor / renderer、VTK mapper 模式与软件渲染器检测状态。可使用内置基准工具评估渲染、GPU 回读、WebP 编码与本地发送耗时：

```bash
# 合成体数据基准测试
uv run python scripts/benchmark_vtk_render.py --process --iterations 8

# 指定本地 DICOM 目录测试
uv run python scripts/benchmark_vtk_render.py --process --dicom-path /path/to/dicom
```

## 测试

```bash
uv run pytest
```

<details>
<summary>产品界面截图（由 DicomVisionClient 仓库同步维护）</summary>

| PET/CT 融合 | PET/CT 手动配准 |
| --- | --- |
| <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/pet_ct_fusion.png" alt="PET/CT Fusion" width="420"> | <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/pet_ct_fusion_registration.png" alt="PET/CT manual registration" width="420"> |

| MPR / 斜切 | 分割与 VOI |
| --- | --- |
| <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/mpr_rotate.png" alt="MPR oblique rotation" width="420"> | <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/segmentation_voi.png" alt="Segmentation and VOI" width="420"> |

| 4D | MTF/FWHM |
| --- | --- |
| <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/4D.png" alt="4D phase playback" width="420"> | <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/mtf_fwhm_1.png" alt="MTF and FWHM" width="420"> |

| PACS Browser | 移动端 PET/CT |
| --- | --- |
| <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/pacs_dicom_import_1.png" alt="PACS Browser" width="420"> | <img src="https://raw.githubusercontent.com/junforge-dev/DicomVisionClient/main/screenshots/mobile_pet_ct_fusion.png" alt="Mobile PET/CT Fusion" width="260"> |

</details>
