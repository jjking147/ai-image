# 多图实时全景拼接系统（Windows x86_64 / RK3588 ARM 双平台同源）

基于 [docs/AI重建项目Prompt.md](docs/AI重建项目Prompt.md) 从零实现的多图实时全景拼接 C++ 系统。  
当前已完成 **Windows x86_64 完整算法与 CPU 稳态管线（P0–P9、P11–P12）**，目标部署端 RK3588（P10：RKNN + RGA + OpenCL）将复用同一份 `cpp/x86_64/image_stitcher.cpp`。

---

## 一、目录结构

```text
.
├── build.sh                  # 一键构建脚本：./build.sh x86 | arm | clean
├── cpp/
│   └── x86_64/
│       ├── image_stitcher.cpp  # ★核心拼接引擎（P0-P9, P11-P12，后续 x86/ARM 共用）
│       ├── xfeat_onnx.{h,cpp}  # XFeat ONNX Runtime 推理与亚像素后处理
│       ├── kpdump.cpp          # 关键点/描述子导出工具（x86 vs ARM 对拍用）
│       ├── simple_stitcher.cpp # 无 ONNX 依赖的最小保底示例
│       └── CMakeLists.txt
├── model/
│   └── xfeat.onnx            # XFeat 静态输入 [1,1,480,640] 预训练模型（2.52 MB）
├── input/                    # 6 组测试序列（合成 + 真实实拍）
│   ├── parterre_8/           # 8x 800x600 平移序列
│   ├── handheld_tilt_8/      # 8x 800x600 微旋转 + 视差 + 曝光偏移
│   ├── rot_seq/              # 6x 720x540 纯旋转（11°/步，f=580）
│   ├── real_newspaper_4/     # 4x 818x1125 实拍手持平面扫描
│   ├── real_boat_6/          # 6x 3888x2592 10MP 实拍户外旋转全景
│   └── real_budapest_6/      # 6x 1142x806 非连续多行图集（边界测试）
└── docs/
    └── AI重建项目Prompt.md    # 分阶段架构规范、验收指标与踩坑清单
```

---

## 二、协作者环境搭建（Windows x86_64）

### 1. 安装 MSYS2 UCRT64 工具链与 OpenCV
1. 安装 [MSYS2](https://www.msys2.org/)（建议安装在纯 ASCII 路径，如 `C:\msys64` 或 `E:\msys64`）。
2. 打开 **MSYS2 UCRT64** 终端安装编译工具与 OpenCV：
   ```bash
   pacman -Syu
   pacman -S --needed mingw-w64-ucrt-x86_64-gcc \
                      mingw-w64-ucrt-x86_64-cmake \
                      mingw-w64-ucrt-x86_64-ninja \
                      mingw-w64-ucrt-x86_64-opencv
   ```
   > `CMakeLists.txt` 已兼容 OpenCV 3.4.5 / 4.x / 5.x（自动适配 `opencv_features`/`opencv_calib` 与 `opencv_features2d`/`opencv_calib3d`）。

### 2. 安装 ONNX Runtime Windows x64 SDK
1. 从 [ONNX Runtime Releases](https://github.com/microsoft/onnxruntime/releases) 下载官方预编译包 `onnxruntime-win-x64-1.20.1.zip`（避免 MSYS2 自带 `onnxruntime` 的 `abseil-cpp` ABI 版本冲突）。
2. 解压到**纯 ASCII 路径**（MinGW `ld` 对含中文路径的绝对 `.dll` 链接会失败），推荐：
   - 默认路径：`E:/msys64/opt/onnxruntime`（免配置，CMake 自动识别）
   - 自定义路径：例如 `C:/opt/onnxruntime`，编译前设置环境变量即可：
     ```bash
     export ONNXRUNTIME_ROOT="C:/opt/onnxruntime"
     ```
   > 构建时会自动将 `onnxruntime.dll` 拷贝到 `cpp/x86_64/build/` 同目录，避免 Windows 误加载 `System32` 里的旧版 DLL。

### 3. 编译
在 MSYS2 Bash / Git Bash 中执行：
```bash
./build.sh x86
```
构建产物位于 `cpp/x86_64/build/`：`image_stitcher.exe`、`kpdump.exe`、`simple_stitcher.exe`。

---

## 三、运行方式与常用命令

在 PowerShell 中运行前将 MSYS2 UCRT64 加入临时 `PATH`（或在 MSYS2 UCRT64 终端中直接运行）：

```powershell
$env:PATH = "E:\msys64\ucrt64\bin;" + $env:PATH
```

### 1. 平面扫描 + 稳态 FPS 与逐像素一致性检验（`PASS_DIAG=1`）
```powershell
$env:PASS_DIAG = "1"
.\cpp\x86_64\build\image_stitcher.exe --xfeat --grid --repeat 20 --profile `
  input\parterre_8\01.jpg input\parterre_8\02.jpg input\parterre_8\03.jpg input\parterre_8\04.jpg `
  input\parterre_8\05.jpg input\parterre_8\06.jpg input\parterre_8\07.jpg input\parterre_8\08.jpg
```

### 2. 10MP 实拍大视场旋转全景（柱面投影）
```powershell
.\cpp\x86_64\build\image_stitcher.exe --xfeat --grid --warp cylindrical --profile `
  input\real_boat_6\01.jpg input\real_boat_6\02.jpg input\real_boat_6\03.jpg `
  input\real_boat_6\04.jpg input\real_boat_6\05.jpg input\real_boat_6\06.jpg
```

### 3. CLI 参数契约与 A/B 环境变量开关
- **CLI 参数**：
  `[--xfeat|--sift|--orb]` `[--global|--grid]` `[--max-keypoints N]` `[--adaptive-kp N]` `[--no-adaptive-dof]` `[--seam-method off|greedy|voronoi|dp|dijkstra|gc]` `[--seam-gate F]` `[--warp planar|cylindrical]` `[--multiband|--no-multiband]` `[--cpu-only|--no-rga|--no-gpu|--no-npu]` `[--repeat N]` `[--profile]`
- **输出位置**：固定写入 `<首图目录>/output/panorama_<方法>.jpg` 与同名 `.png`。
- **A/B 调试开关（环境变量）**：
  - `NO_PHASE_REFINE=1` / `NO_GAUGE_FIX=1` / `NO_EXPOSURE=1` / `NO_FEATHER=1` / `NO_DIST_BLEND=1` / `NO_POISSON=1` / `NO_CROP=1`
  - `NO_XFEAT_SUBPIX=1`（关闭 XFeat 亚像素峰值精修）
  - `NO_LK_REFINE=1`（关闭高分辨率柱面 GFTT+LK 精配）
  - `NO_EDGE_SEAM_GATE=1`（回退到仅全重叠均值切缝门控）
  - `VERIFY_POISSON=1`（对比 `cv::seamlessClone`）
  - `PASS_DIAG=1`（稳态帧 vs 首帧逐像素校验，`mean|d|=0, max=0`）
  - `STEADY_NAIVE=1`（切换未融合基线稳态渲染做性能 A/B）

---

## 四、当前实测基线（x86_64 16 线程 OpenMP）

| 数据集 | 模式 | 关键精度指标 | 稳态性能 / `PASS_DIAG` |
| :--- | :--- | :--- | :--- |
| `parterre_8` (8×800×600) | planar | `avg mean\|diff\|=1.68, edge_err=1.87` | **`9.79 ms` (102.2 FPS)** / `0.0000` |
| `handheld_tilt_8` (8×800×600) | planar + 5 Poisson ROI | `vs seamlessClone mean\|d\|=0.99~1.94` | **`7.79 ms` (128.3 FPS)** / `0.0000` |
| `real_newspaper_4` (4×818×1125) | planar + 2 Poisson ROI | `valid_keep=89.6%, invalid=0` | **`10.47 ms` (95.5 FPS)** / `0.0000` |
| `real_boat_6` (6×3888×2592) | cylindrical + LK + P5/P7 | `avg mean\|diff\|=6.87, edge_err=16.32`（优于 SIFT `7.18/18.27`） | 特征 `183 ms`（SIFT 18×） |

---

## 五、团队协作规范（Git 分支与 PR 流程）

### 1. 分支管理（禁止直接向 `main` 强推）
```bash
# 每次新任务前先同步最新 main
git checkout main
git pull origin main

# 按任务类型创建独立分支：feat/* | fix/* | perf/* | docs/*
git checkout -b feat/your-feature-name

# 本地开发、测试通过后提交并推送自己的分支
git add <改动文件>
git commit -m "feat: 简明描述本次改动"
git push -u origin feat/your-feature-name
```
推送后在 GitHub 发起 **Pull Request** 合并至 `main`。

### 2. 提交与 PR 前检查清单
- **硬性约定**（见 [docs/AI重建项目Prompt.md](docs/AI重建项目Prompt.md)）：
  1. 任何算法改动都应提供可 A/B 的 CLI 或环境变量开关，并在 PR 描述中附上改前/改后量化数据。
  2. 涉及稳态路径（P11）的改动，必须跑 `PASS_DIAG=1 --repeat 20` 证明 `mean|d|=0.0000, max=0`。
  3. 保持 `image_stitcher.cpp` 单源架构，不复制几何逻辑；不要提交 `build/`、`input/*/output/` 等生成物。
- **避免合并冲突建议**：目前核心算法集中在 `cpp/x86_64/image_stitcher.cpp`，多人并行开发前建议先在 Issue/群里约定模块边界（例如一人负责 `cpp/arm/` RK3588 移植，一人负责 `x86_64` 柱面稳态或无序图集定序）。
