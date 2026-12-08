# DicomVision Server

[简体中文](README.md) | [English](README.en.md)

DicomVision Server 是 DicomVision 的 FastAPI + Socket.IO 后端核心，负责 DICOM 解析与发现、PACS 查询拉取、未加窗数值切片及体数据传输、MPR / CPR / 4D / VTK 3D 渲染、PET/CT 定量与融合、分割、测量、物理 QA、本地 AI 调度以及桌面端嵌入式后端打包。

## 架构与共享内核

Server 是 DICOM 解析、几何重建、视图状态与计算密集型分析的执行层，通过稳定的 REST + Socket.IO 接口同时服务 Electron 桌面端、[Web/桌面客户端](https://github.com/junforge-dev/DicomVisionClient) 与原生 [iOS 客户端](https://github.com/junforge-dev/DicomVisionIOS)：

- **共享内核（Isotome）**：23 项核心后端服务统一基于开源内核 [Isotome](https://github.com/junforge-dev/isotome)（`isotome-core`、`isotome-ai`、`isotome-pacs`），与原生桌面工作站 [VoxPlane](https://github.com/junforge-dev/voxplane) 共用像素编解码、MPR/CPR 重采样、PET 定量、伪彩 LUT、NRRD/SR/GSPS、脱敏、MTF/FWHM/水模 QA、PACS 与本地 AI 校验逻辑。
- **混合渲染与数值传输**：支持面向 Hybrid-Plane 客户端渲染的未加窗数值切面接口（`/api/v1/view/slice`）、受边界与 LOD 约束的 `volume-v1` 体传输（`/api/v1/view/volume`），以及 `Remote frameId / dataVersion` 一致性契约。
- **3D GPU 管线**：基于 VTK 的 3D 体绘制（VR）与表面绘制（Surface），可选独立 GPU 渲染进程，支持 WebRTC 低延迟交互预览与无损 WebP 最终帧。
- **安全导入校验**：支持 DICOM 文件、目录、Web 上传及 ZIP / 7z / RAR 压缩包；在扫描前严格校验路径安全、条目数量、解压总大小与压缩比。

## 生态仓库

- **Server**：[https://github.com/junforge-dev/DicomVisionServer](https://github.com/junforge-dev/DicomVisionServer)
- **Web / Electron Client**：[https://github.com/junforge-dev/DicomVisionClient](https://github.com/junforge-dev/DicomVisionClient)
- **iOS Client**：[https://github.com/junforge-dev/DicomVisionIOS](https://github.com/junforge-dev/DicomVisionIOS)
- **Shared Kernel**：[https://github.com/junforge-dev/isotome](https://github.com/junforge-dev/isotome)

## 核心能力

- **影像加载与预处理**：支持文件夹、单文件、浏览器上传、ZIP/7z/RAR 压缩包与示例数据加载；提供缩略图、角标信息、DICOM Tag、序列/实例索引与视图 metadata。
- **PACS 集成**：支持 DICOMweb（QIDO-RS / WADO-RS）与传统 DIMSE（`C-ECHO` / `C-FIND` / `C-GET`）查询与拉取。
- **多模式浏览与重建**：支持 2D、Compare、Layout、正交及斜切 MPR、MIP、曲面重建 CPR（`/api/v1/view/cpr`）、3D VR / Surface、4D 时相播放与 PET/CT 融合。
- **4D 与门控 CT 一致性**：4D MPR 在切相时保留患者空间坐标（LPS）与切面方向；已识别各相须分别满足 MPR 要求，同一有效参考系内允许原点、像素间距与层数不同，缺失全部 `FrameOfReferenceUID` 时仅允许同网格切换；`Gated, n%` 序列还会校验采集 UID、重建核与重建算法一致性。
- **3D 交互能力**：支持自适应预设、Surface 参数、去床板、自由形状裁剪、相机重置与移动端视口适配。
- **定量分析与 QA**：支持测量 ROI 统计、点源 MTF（含高斯负旁瓣回退 Tukey 的 `422` 结构化报错）、斜坡线 FWHM、水模 QA（CT 值、噪声、均匀性与空气报告）及实时 hover/draft 交互。
- **分割与本地 AI**：提供 MPR 阈值分割、球形 VOI、NRRD / DICOM SEG 数据流（`/api/v1/segmentation/*`），以及本地 TotalSegmentator、MONAI 肺结节与 PyRadiomics 组学进程监管与校验接口（`/api/v1/ai/*`）。
- **DICOM 编辑与导出**：支持 Tag 修改、批量任务、选择性 DICOM 元数据导出（不改动像素内容，不擦除烧录文字）、DICOM SR/GSPS 及工作区资源生命周期接口（`/api/v1/workspace/*`）。

## 产品截图

截图统一维护于 Client 仓库：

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

## 快速开始

### 本地开发运行

```bash
uv sync
uv run python run.py
```

默认端点：

- **HTTP**：`http://127.0.0.1:8000`
- **健康检查**：`http://127.0.0.1:8000/health`
- **Socket.IO**：`http://127.0.0.1:8000/socket.io`
- **OpenAPI / ReDoc**：`http://127.0.0.1:8000/docs` 与 `/redoc`（生产环境需设置 `EXPOSE_API_DOCS=true` 开放）

### Docker 部署

仓库根目录的 [Dockerfile](Dockerfile) 基于 `python:3.13-slim`，已内置 `git`（用于构建期从 GitHub 拉取 `isotome` 依赖）、`uv` 与中文字体包 `fonts-noto-cjk`，可直接配合 `DicomVisionClient/deploy/docker-compose.yml` 部署 Web 与后端服务。

## 配置与环境变量

PNG 与 DICOM Secondary Capture 的角标、测量及注释文本由服务端渲染写入像素。若导出包含中文，**后端宿主机或容器**需具备可用中文字体（macOS：冬青黑体简体；Windows：微软雅黑；Debian/Ubuntu：`fonts-noto-cjk`）。缺少可用字体时导出返回 `422` 错误，不会渲染方框替代文字。

常用环境变量（均定义于 `app/core/config.py`）：

- **基础与文档**：`APP_ENV`（`development` / `production`）、`APP_HOST`、`APP_PORT`、`CORS_ORIGINS`（JSON 数组字符串）、`EXPOSE_API_DOCS`、`LOG_LEVEL`
- **3D 渲染与传输**：`VTK_RENDER_PROCESS_ENABLED`（独立 VTK GPU 渲染进程）、`VTK_SHARED_MEMORY_MAX_BYTES`（默认 `1 GiB`）、`DICOMVISION_3D_TRANSPORT`（`webp` 或 `webrtc`）、`DICOMVISION_WEBRTC_VIDEO_CODEC`、`DICOMVISION_WEBRTC_VIDEO_BITRATE_BPS`、`DICOMVISION_WEBRTC_VIDEO_FPS`
- **样例与上传限制**：`WEB_SAMPLE_DICOM_PATH`、`WEB_UPLOAD_DICOM_ROOT`、`WEB_UPLOAD_MAX_FILES`、`WEB_UPLOAD_MAX_BYTES`、`WEB_UPLOAD_MAX_ARCHIVE_ENTRIES`、`WEB_UPLOAD_MAX_ARCHIVE_UNCOMPRESSED_BYTES`、`WEB_UPLOAD_MAX_ARCHIVE_COMPRESSION_RATIO`、`WEB_UPLOAD_MAX_AGE_SECONDS`
- **PACS 缓存**：`PACS_WADO_CACHE_ROOT`、`PACS_WADO_CACHE_MAX_AGE_SECONDS`、`PACS_WADO_CACHE_CLEANUP_INTERVAL_SECONDS`
- **本地 AI 安全控制**：`LOCAL_AI_PYTHON_PATH`、`LOCAL_AI_WEIGHTS_PATH`、`LOCAL_AI_CAPABILITY`、`LOCAL_AI_ALLOWED_ORIGINS`、`LOCAL_AI_TIMEOUT_SECONDS`

## 常用 API

基础路径：`/api/v1`（健康检查 `/health` 位于根路径）

- `POST /dicom/loadFolder`、`POST /dicom/upload`、`POST /dicom/loadSample`、`POST /dicom/tags`
- `POST /pacs/dicomweb/studies`、`POST /pacs/dicomweb/series`、`POST /pacs/dimse/studies`、`POST /pacs/dimse/series`
- `POST /view/create`、`POST /view/slice`、`POST /view/volume`、`POST /view/cpr`、`POST /view/operation`、`POST /view/export`、`POST /view/setSize`、`POST /view/close`
- `POST /view/mtf/analyze`、`POST /view/qa/ramp/analyze`、`POST /view/qa/water/analyze`
- `GET /ai/capabilities`、`POST /ai/jobs`、`POST /segmentation/slice`、`GET /workspace/stats`

## 桌面端 PyInstaller 打包与自检

Windows：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build-desktop-bundle.ps1
```

跨平台 Python 脚本（macOS / Windows）：

```bash
python3 scripts/build_desktop_bundle.py
```

脚本已自动收集 `vtk`、`pyjpegls`、`python-gdcm` 以及 `isotome_core`、`isotome_ai`、`isotome_pacs` 子模块，默认输出至 `dist/DicomVisionServer/`。可通过 `--self-test` 验证冻结环境下的 DICOM 像素解码器与三大 `isotome_*` 内核模块：

```bash
# 源码环境自检
uv run python desktop_entry.py --self-test

# 打包产物自检（Windows 为 DicomVisionServer.exe --self-test）
./dist/DicomVisionServer/DicomVisionServer --self-test
```

## VTK 渲染诊断与 Benchmark

macOS 默认在独立 GPU 进程中运行 3D VTK 渲染，启动日志会记录 OpenGL vendor / renderer、mapper 模式与软件渲染检测状态。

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
