# Changelog

## v3.6.1 Release candidate

- 与 Client 3.6.1 配套。锁定 Isotome Core、PACS、AI 到 `b88b0eae`。旧版桌面内置服务也需同步更新。
- 创建元数据副本时，若需保留的技术编码可能包含用户选定去除的身份信息，整批停止。原像素仍会保留。
- MPR 分割支持核对开始编辑时的影像版本。服务拒绝方向轴无效的区域，丢弃换源、切换 PET 单位或后续编辑前启动的过期统计。
- PACS 支持核对所选患者、签发机构和实例总数。截断、重复或身份冲突的批次会在注册前停止。恢复连接后可确认已登记的序列，取消和清理任务保留仍在使用的文件。
- 修复切层预览可能重复旧图、缺失 SOP 实例标识导致层号错位、窄窗与反相灰阶偏差、首图编码不符。无法可靠引用的层不可用于体重建或结构化结果引用。
- 实时导出可核对已显示帧。CPR 导出检查覆盖像素数据后的身份风险声明。去标识副本保留原像素，需另行核对图中文字或可辨认特征。
- 远端手势可核对已呈现的图像和几何。融合四窗分别使用各自的测量平面，关闭手动配准后不再接受残留拖动。
- 修正显示变换后的 SR 和 GSPS 原图坐标。无法可靠引用的重建或融合图限制结构化导出。普通二次捕获保留来源签发机构，身份已移除或编号为空的来源不会重新带入签发机构。
- 独立服务在 `production` 或 `prod` 下未设置 `CORS_ORIGINS` 时，HTTP 与 Socket.IO 默认检查同源。生产模式的显式来源名单在处理请求前生效，空名单 `[]` 将拒绝所有带 Origin 的请求。分站部署请先按[升级清单](docs/upgrade-3.6.1.zh-CN.md)指定浏览器来源，再检查代理和认证。

## v3.6.0 Pre-release

- 与 Client 3.6.0 配套，新增标准 DICOM SEG 读写和桌面自检，修复多图 GSPS 标注遗漏与源文件更新后的旧标注残留。
- 复核患者、检查和原图引用，避免同编号的不同病例被自动合并。保留手动配准操作。
- 更新 Isotome 至 0.2.0，改进 MR、VOI LUT、PET 采样与体绘制方向校验。
- 演示容器使用生成的 27 层 CT 模体。历史样例目录不再用作默认输入。

## v3.5.0 - 2026-12-08

### 架构与内核统一

- 将 23 项核心后端服务统一迁移至独立共享内核 `junforge-dev/isotome`（`v0.1.0`），覆盖像素编解码、MPR/CPR 重采样、PET 定量、伪彩 LUT、NRRD 分割 IO、DICOM SR/GSPS 导出与导入、去标识化、Bead MTF / Ramp FWHM / 水模 QA、PACS DIMSE / DICOMweb 与本地 AI 进程及输出校验。

### 新增与改进

- 新增 `Remote frameId` / `dataVersion` 契约校验，并新增受边界限制且支持 LOD 缩放的 `volume-v1` 传输接口，清理已废弃渲染兼容层。
- 完善容器与桌面端打包：在 `Dockerfile` 中补齐 `git` 以支持构建期拉取 `isotome` 依赖；在 PyInstaller 打包脚本中加入 `isotome_core`、`isotome_ai`、`isotome_pacs` 子模块收集，并在 `--self-test` 中校验三大内核模块可导入性。

### 修复

- 修复高斯法 MTF 因负旁瓣回退 Tukey 后遇到有效背景不足时，丢失 `"Gaussian sidelobe fallback"` 前缀导致 HTTP 422 未返回 `mtf-fallback-background-incomplete` 的回归问题。

## v3.2.5 - 2026-08-28

### 新增

- 新增结构化体数据兼容性结果，覆盖切片数量、空间坐标、方向、PixelSpacing、重复位置、不规则层距和多帧限制。
- 4D 能力检查逐相位复用 MPR 几何校验；任一相位不兼容时返回分组后的明确原因。
- MTF 点源分析增加径向及 W/H 方向 MTF50、MTF10、FWHM、Nyquist 和质量警告。

### 改进

- MTF 在完整矩形 ROI 上进行稳健背景拟合、点源极性识别、半高交点插值和零填充频谱计算。
- 对过小 ROI 自动扩展，对零频响应不稳定和低信噪比场景提供带警告的降级结果；不可恢复条件返回结构化 `422`。
- Stack/PET 调窗预览使用全尺寸后端渲染，并统一初始适配、resize 和 reset 的物理比例计算。
- MPR、3D、4D 创建前执行统一兼容性检查，避免留下无法渲染的 View 或 ViewGroup。

### 修复

- 修复 FWHM 使用像素计数近似、MTF 阈值未穿越时返回频率末端值，以及曲线被错误强制裁剪的问题。
- 修复 DICOM `[row, column]` PixelSpacing 在 W/H FWHM 和方向 MTF 中的映射问题。
- 修复非正方形 PixelSpacing 影像在初始显示、视口调整和 reset 后比例或缩放不一致的问题。
- 修复 4D 仅识别时间相位、但未验证各相位能否构建 MPR 的问题。

### 测试

- 增加高斯点源解析真值、方向性分辨率、边缘裁切、低信噪比、Nyquist 和结构化错误测试。
- 增加体数据几何兼容性、4D manifest、View 生命周期和 Stack 物理 contain-fit 回归测试。

## v3.1.1 - 2026-07-15

### Highlights

- Stabilized server-authoritative hover coordinates and pixel-value formatting for 2D and MPR views.
- Improved server-side pan/zoom state application, MPR interaction handling, 3D rendering workflows, surface presets, clipping, and remove-bed processing.
- Added regression coverage for hover values, drag math, view lifecycle, socket state, rendering, and overlay geometry.

## v3.1.0 - 2026-07-09

### 新增

- 新增 3D 自适应模板生成，覆盖 AAA、CT、CTA、MR、CBCT 等模板。
- 新增 Surface 渲染参数规范化和 modality/强度自适应 isoValue。
- 新增渲染时去床板 mask、自由形状视空间裁剪和 removeBed/clip 缓存 token。
- 新增 macOS 本地 demo 数据优先路径，部署环境继续使用默认 bundled sample。

### 改进

- 优化 VR/Surface preview/final 渲染状态复用，减少亮度、尺度和相机跳变。
- 优化 3D 旋转状态和 interactionId 抑制逻辑，避免旧 preview/final 覆盖新交互。
- 优化 AAA soft-detail 策略，增强低对比 CT 主体、圆形结构和高密度白色金属点显影。
- 优化 3D 初始相机 fit，按 volume bounds 和 viewport aspect 自动设置构图。

### 修复

- 修复 3D reset 固定回 Bone preset 的问题，改为恢复后端自动默认模板。
- 修复移动端/局域网开发时后端地址不随页面 host 变化导致连接失败的问题。
- 修复去床板算法误删中央主体结构的问题。

## v3.0.0 - 2026-06-23

这是一次大型后端版本升级，为前端 v3.0.0 的 PET/CT Fusion、MPR 分割、右侧结果区和移动端工作流提供渲染、状态和 socket 支撑。

### 新增

- 新增 PET/CT Fusion 服务能力，覆盖 CT/PET/融合/MIP 多视口渲染、PET-only 渲染、手动配准预览、配准接受/保存和 socket 状态分发。
- 新增 MPR segmentation 后端能力，支持阈值分割、VOI、统计指标、overlay/sidecar 数据、preview metadata 和渲染 intent。
- 新增 PET 独立影像和 PET-only 视口的显示参数、伪彩/强度范围、白底渲染和 viewport metadata 支撑。
- 新增更完整的 viewer render dispatch、view group registry、view registry 和 socket runtime 路径，支持更复杂的多视口同步。

### 改进

- 优化 PACS DIMSE/WADO job 启动和查询路径，减少应用启动阶段不必要的阻塞。
- 优化 MPR oblique/reslice、viewport transform、annotation overlay 和 layered renderer 的状态传递。
- 扩展 view schema/model，统一前端多视图、PET/CT、分割、配准和渲染参数的数据结构。

### 修复

- 修复 PET-only fusion viewport 背景、显示范围和渲染结果不稳定的问题。
- 修复 PET/CT 手动配准预览、渲染 dispatch 和 socket 更新过程中的状态漂移问题。
- 修复 MPR 分割 overlay intent、threshold ghost projection、VOI overlay 和 preview metadata 稳定性问题。
- 修复 annotation/render intent 在多视图和分割场景下的兼容问题。

### 测试

- 新增和扩展 `test_viewer_fusion.py`、`test_viewer_pet_view.py`、`test_mpr_segmentation.py`、socket/render dispatch、annotation、pseudocolor 和 MPR oblique 相关测试。
