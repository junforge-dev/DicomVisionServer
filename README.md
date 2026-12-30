# DicomVision Server

[简体中文](README.md) | [English](README.en.md)

**3.6.1 候选版**与 Client 3.6.1 配套。请先查看[升级清单与兼容限制](docs/upgrade-3.6.1.zh-CN.md)。先更新服务端、内核依赖和桌面内置服务，再切换客户端和[生产来源配置](#生产站点的来源设置)。[3.6.0 预发布下载](https://github.com/junforge-dev/DicomVisionClient/releases/tag/v3.6.0)中的 Windows 压缩包和校验和仅适用于上个版本。

升级后，DICOMweb 的查询和下载地址须同源。请将地址里的凭据、查询参数移到受支持的认证字段或同源网关。在 PACS 中重新选择检查和序列，以便核实患者、签发机构和实例数量。旧客户端仍可省略新增字段。

实时导出可传入当前图像的 `expectedFrameId`。在保存或分享前，核对返回的 `X-DicomVision-Export-Frame-Id`。收到 409 时等待新图再操作，缺少回显时先确认服务端已升级。固定帧 PNG 沿用 `exportFrameToken`，本地渲染沿用 `clientSnapshot`。每次请求仅传其中一个字段。详见[变更记录](CHANGELOG.md)。

Docker 和 Render 默认使用自动生成的 27 层合成 CT。演示接口会忽略指向仓库历史样例目录的旧配置。源码运行时可执行 `python scripts/create_demo.py generated-demo` 生成示例。需要自定义时，设置 `WEB_SAMPLE_DICOM_PATH` 指向获准展示的目录。

**面向多端 DICOM 医学影像工作站的 FastAPI + Socket.IO + VTK 后端计算与渲染引擎**

`Python >= 3.13` · `FastAPI + Socket.IO` · `VTK 9.6` · 共享内核 [`Isotome b88b0eae`](https://github.com/junforge-dev/isotome/commit/b88b0eae208755e8f4b7f6fedc0ff0fcd7c9f32a) · 支持 Electron / Web / iOS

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
- **混合渲染**。配套 Web 默认优先使用 `slice-v1` 数值切片，可按视图能力回退服务端位图。构建客户端时设 `VITE_CLIENT_SLICE_RENDERING=0` 选择位图，服务端的 `POST /api/v1/view/slice` 与受限的 `POST /api/v1/view/volume` 仍可用。常规 3D 由服务端 VTK 绘制，默认传输 WebP，WebRTC 需另行启用。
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

### HTJ2K 读取（开发版）

服务端通过 Isotome 0.2.1 读取 [HTJ2K 完整帧](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_10.18.html)。支持无损 `.201`、无损 RPCL `.202` 和允许有损的 `.203`。现有单帧序列可以生成缩略图、校准后的数值切片和远程渲染图像。规则网格可用于 MPR。多帧对象仍受现有查看器限制，不会只取首帧。未加入 HTJ2K 编码、自动转码或按字节范围渐进解码。

- 兼容性检查读取 [DICOM 压缩历史](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.html)。`(0028,2110) = 01` 返回 `lossy-compression-history`，即使 PACS 已解压也会提示。其余 `.203` 实例返回 `htj2k-lossy-possible`。该传输语法也允许无损。
- 首次 WADO 请求在常规格式后列出无损 `.201` 和 `.202`，允许 PACS 直接返回已存储的无损 HTJ2K。仅 HTTP 406 会触发一次只接受这两种语法的重试。两次均核对检查、序列与实例 UID。分段响应不能作为完整实例导入。
- DIMSE C-GET 可在同一连接接收经典 CT、MR 的三种 HTJ2K 表示。经典 PET 每次连接由对端选择一种 HTJ2K 语法。身份不符、实例重复或传输不完整时导入失败。本地合成 CT 联调中，dcm4chee 5.35.0 可通过 C-GET 返回三种原码流。Orthanc 1.12.9 通过 C-GET 返回 `0xC000` 并记录未知传输语法，同一组实例改用 DICOMweb 可正常下载。

升级时同步更新后端依赖和桌面内置服务。运行 `--self-test` 检查三种传输语法的实际解码结果。`htj2kMaxAbsErrors` 只描述内置的合成测试图像。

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

### 远端测量与结构化导出

远端位图矩阵以第一个采样中心为 (0, 0)。将原图点乘 `imageToCanvasMatrix` 得到画布采样坐标。用于绘图和十字线的归一化位置为该值分别除以位图宽高。若指针按画布外沿计数，先换算到位图尺寸，再各减 0.5 个画布像素。回显时反向换算。位移量和数值帧的患者空间坐标沿用原定义。

- 远端位图的正式帧声明 `supportsFrameCheck: true` 时，在开始绘制时记录已显示的 `frameId`。测量、标注和 MTF 请求使用该值作为 `expectedFrameId`。长按、移动和提交沿用同一个值。核对回执中的 `frameId`。收到 `displayed-frame-changed` 时撤销临时绘制，等待新图。快速预览不用于测量。旧端可继续省略该字段，这时无法核对客户端正在显示哪一帧。
- 配准开关作用于整个 PET/CT 窗组。明确发送 `fusionManualRegistration: false` 后，保留当前配准并拒绝后续拖动。重新启用后从 `start` 开始，同一手势的窗、工具与交互编号保持一致。载入、保存、重置仍可单独执行。
- 结构化导出前检查位图帧或数值帧 `metadata` 中的 `supportsSourceGeometryExport`。原片 SR 按源图坐标引用，GSPS 仅限原始灰阶 Stack。远端 MPR 的 SR 仅支持有患者空间坐标的非投影自由勾画。数值融合视图的单层 CT 或 PET 轴位可在坐标系有效时导出 SR。其余融合、投影及 3D 视图可使用 PNG 或 DICOM 二次捕获。二次捕获保留患者资料，图像中也可能含有可识别文字。

## 运行与部署

### 本地开发启动

```bash
uv sync --frozen
APP_HOST=127.0.0.1 uv run --frozen python run.py
```

以上命令在本机启动。未配置时，`run.py` 使用 `APP_ENV=development` 并监听 `0.0.0.0:8000`。可在 `/health` 检查服务，开发模式下可查看 `/docs`。生产模式默认关闭 API 文档。

在反向代理后使用单个 Uvicorn 工作进程。将 `/health`、`/api/` 与支持 WebSocket 升级的 `/socket.io/` 转到同一个 `app.main:app` 进程。工作区和视图状态保存在该进程中。

```bash
uv sync --frozen --no-dev
APP_ENV=production uv run --frozen --no-dev uvicorn app.main:app --host 127.0.0.1 --port 8000 --ws-ping-timeout 65
```

双窗的首帧和心跳共用一个连接。为了让两张 512 × 512 浮点图在低带宽下依次到达，服务端每 25 秒发送一次心跳，等待响应的上限为 60 秒。如果自行启动 Uvicorn，请加上 `--ws-ping-timeout 65`。反向代理的空闲超时建议大于 85 秒。主动关闭连接仍会立即通知客户端。静默断网时，浏览器可能等待约 85 秒才触发重连。

若订阅确认和 Socket 尺寸请求都未到达，浏览器可以通过 HTTP `/view/setSize` 重新提交尺寸。该请求会为已经订阅的连接安排图像。响应中的 `supportsConditionalBind: true` 表明浏览器可在等待 3 秒仍未收到图像时，用 `bind_view` 的 `renderIfUnbound: true` 只为当前连接缺失的订阅触发首图。重连或补取确实丢失的画面时省略此字段。旧版服务端没有此能力标志，浏览器会给排队的图像留出 7.5 秒。此后仍无消息头时，旧服务端可能重复发送。建议先更新服务端，再更新浏览器端。

### Docker 容器部署

使用 `.github/workflows/deploy-web.yml` 时，请在服务端和客户端两个仓库分别设置 `JDCLOUD_DEPLOY_HOST`、`JDCLOUD_PUBLIC_ORIGIN` 和 SSH 认证。若依赖旧地址，先明确填写原有目标。浏览器与 API 分站，或使用 `same-origin` 且外层终止 TLS、内层仅能看到 HTTP 时，还需设置 `JDCLOUD_WEB_BROWSER_ORIGIN` 为实际浏览器来源。详见客户端 `deploy/README.md`。目标缺失时工作流会在上传前停止。

新装 Actions 站点请使用专用空目录。已有 Git 检出或自定义 Compose 站点请沿用原方式更新。先核对原项目名、`/data` 实际挂载和上传限额，详见[升级清单](docs/upgrade-3.6.1.zh-CN.md#自建站点的来源与回滚)。

成对上传需要客户端的 `deploy/apply-upload.sh` 和 `deploy/check-site-settings.sh`。请将数据和手工改动放在两个受管源码目录之外。部署失败会尝试恢复上一对源码。若保留了 `.dicomvision-upload/pending`，请先核对日志和备份再重试。运行中的容器、数据卷和 `/health` 需另外检查。

根目录 [Dockerfile](Dockerfile) 基于 `python:3.13-slim`。构建阶段通过 `uv` 导出锁定的依赖，并通过 Git 拉取 Isotome。运行镜像包含 Python 虚拟环境和 `fonts-noto-cjk`，直接启动 Uvicorn。使用 `DicomVisionClient/deploy/docker-compose.yml` 时请核对网页构建模式和示例目录。镜像内生成的样例位于 `/app/generated-demo`。

> **中文字体提示**：PNG 与 DICOM Secondary Capture 的角标、测量及注释文本由服务端渲染写入像素。若导出包含中文，后端宿主机或容器必须安装中文字体（macOS：冬青黑体简体；Windows：微软雅黑；Debian/Ubuntu：`fonts-noto-cjk`）。缺少可用字体时导出返回 HTTP `422`，不会渲染方框替代文字。

## 环境变量配置

全部配置项定义于 [app/core/config.py](app/core/config.py)：

| 分类 | 环境变量 | 说明 |
| --- | --- | --- |
| **基础服务** | `APP_ENV`, `APP_HOST`, `APP_PORT`, `CORS_ORIGINS`, `EXPOSE_API_DOCS`, `LOG_LEVEL` | 运行模式（`development`/`production`）、监听地址、`CORS_ORIGINS`（JSON 数组字符串）与 API 文档开关。 |
| **3D 与 GPU** | `VTK_RENDER_PROCESS_ENABLED`, `VTK_SHARED_MEMORY_MAX_BYTES`, `DICOMVISION_3D_TRANSPORT`, `DICOMVISION_WEBRTC_VIDEO_CODEC`, `DICOMVISION_WEBRTC_VIDEO_BITRATE_BPS`, `DICOMVISION_WEBRTC_VIDEO_FPS` | 独立 GPU 渲染进程、共享内存上限（默认 `1 GiB`）、3D 传输模式（`webp` / `webrtc`）与视频码率/帧率参数。 |
| **Web 数据源** | `WEB_SERVER_FOLDERS_ENABLED`, `WEB_PACS_ENABLED` | Web 镜像和托管模板默认关闭服务器路径与 PACS，支持上传与示例。接入前请核对[升级说明](docs/upgrade-3.6.1.zh-CN.md#检查-web-数据源)。 |
| **样例与上传** | `WEB_SAMPLE_DICOM_PATH`, `WEB_UPLOAD_DICOM_ROOT`, `WEB_UPLOAD_MAX_FILES`, `WEB_UPLOAD_MAX_BYTES`, `WEB_UPLOAD_MAX_ARCHIVE_ENTRIES`, `WEB_UPLOAD_MAX_ARCHIVE_UNCOMPRESSED_BYTES`, `WEB_UPLOAD_MAX_ARCHIVE_COMPRESSION_RATIO`, `WEB_UPLOAD_MAX_AGE_SECONDS` | Web 示例数据路径、上传临时目录、文件/体积配额及压缩包安全限制。 |
| **PACS 缓存** | `PACS_WADO_CACHE_ROOT`, `PACS_WADO_CACHE_MAX_AGE_SECONDS`, `PACS_WADO_CACHE_CLEANUP_INTERVAL_SECONDS` | PACS 拉取缓存根目录、过期保留时长与清理周期。 |
| **本地 AI** | `LOCAL_AI_PYTHON_PATH`, `LOCAL_AI_WEIGHTS_PATH`, `LOCAL_AI_CAPABILITY`, `LOCAL_AI_ALLOWED_ORIGINS`, `LOCAL_AI_TIMEOUT_SECONDS` | 本地推理 Python / 权重路径、桌面访问凭证（capability token）、来源白名单与超时限制。 |

### 生产站点的来源设置

先升级服务端，再启用新的 [.env.web.production](.env.web.production)。该模板使用 `CORS_ORIGINS=["same-origin"]`，HTTP 和 Socket.IO 按浏览器来源检查协议、主机及端口。反向代理应保留外部 Host 和非默认端口。TLS 在外层终止时，请确保应用通过可信代理获得正确的协议，或在列表中明确加入外部 HTTPS 来源，例如 `["same-origin","https://viewer.example.org"]`。每项仅填来源，省略路径及尾部斜杠。

服务自动读取当前目录的 `.env`。使用其他模板时须由部署工具加载。`APP_ENV=production` 或 `prod` 且未设置 `CORS_ORIGINS` 时，默认采用同源策略。**旧的跨站部署请在升级前明确加入浏览器来源。** 显式配置始终优先，包括旧的 `["*"]`。不要把通配符与 `same-origin` 放在同一列表中。开发模式默认保留通配符。

生产模式下，名单只列具体网址时，带 Origin 的 HTTP 和 Socket.IO 请求须精确匹配其中一项。同一站点也要使用时，请加入 `same-origin`。显式空名单 `[]` 会产生启动警告并拒绝所有带 Origin 的请求。原生客户端仍可省略 Origin。生产入口仍需配置身份验证和访问控制。

默认同源策略拒绝 `Origin: null`。配套 Electron 文件页使用单独的桌面入口，详见[迁移清单](docs/upgrade-3.6.1.zh-CN.md)。仅在 WebSocket 升级时，同源策略还接受原生应用按连接协议发送的 `ws://` 或 `wss://` 来源，主机和端口仍须一致。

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
