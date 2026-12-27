# 从零指挥 AI 重建本项目（Prompt 手册）

> 用途：把本文件整体贴给一个**完全不知道本项目**的 AI，再按「驱动话术」逐阶段下达指令，即可从空目录复现出这套多图实时全景拼接系统。
> 注意：本文件描述的是**目标与验收标准**，不是可抄袭的代码。AI 需要自己实现。

---

## 一、总控 Prompt（第一步，整段贴给 AI）

```
你是一名 C++ 计算机视觉工程师。我们要从零实现一套「多图实时全景拼接」系统，
最终部署到 RK3588 板端，固定机位稳态 30+ FPS。

【场景】手持/机架平移扫描序列：相邻帧以大范围平移为主，伴随少量旋转和轻微透视变化。
边扫边拼，输入 4~12 张有序图片，输出一张全景图（jpg + 无损 png）。

【双平台，同一份核心源码】
- 开发/调试机：x86_64 Windows，MinGW + OpenCV 4.8（含 stitching/photo）+ ONNX Runtime
- 部署机：RK3588 (aarch64)，OpenCV 3.4.5 静态库 + librknnrt(NPU) + librga(RGA) + libmali(Mali-G610 OpenCL)
- 核心算法文件 x86 与 ARM 完全共用一份 image_stitcher.cpp；
  差异只在①特征后端(ONNX vs RKNN) ②GPU/RGA 加速的有无（用 #ifdef USE_OPENCL 和运行时 hw_flags 守护，
  x86 编译时自动走 CPU 回退）。这一点是硬约束：不许写两份几何逻辑。

【硬性工程约定】
1. 每引入一个算法改进必须能 A/B：要么 CLI 开关、要么环境变量开关，且能给出一组量化指标的前后对比。
2. 不许“看起来在跑实际没跑”：所有硬件加速路径必须有运行时日志（如 [OCL] kernel 名 compiled OK）。
3. 每阶段结束必须能编译通过、跑通、给出指标；不许一次堆五个改动再一起调。
4. 不许引入与任务无关的重构、美化、注释补全。

【交付节奏】我会按阶段给你指令（P0..P12）。每次只做我指定的那个阶段。
每阶段完成后，用这个格式汇报：
  - 改了什么（文件:行）
  - 怎么验证的（命令行）
  - 量化结果（改前 / 改后）
  - 遗留风险
现在请先做 P0，等我说“下一个”再做 P1。

【绝对不要做的事】见我随后给出的「已否决方向」和「踩坑清单」，那些是花了大量时间试错得到的结论。
```

---

## 二、目录与文件契约（让 AI 一次建对）

```
E:\项目复现/
├── build.sh                  # 支持 ./build.sh x86 | arm | clean，自动探测平台
├── README.md
├── docs/                     # 方案、流程、参数手册
├── cpp/
│   ├── x86_64/               # PC 侧
│   │   ├── image_stitcher.cpp  # ★唯一核心实现（x86/ARM 共用）
│   │   ├── xfeat_onnx.{h,cpp}  # XFeat ONNX 后端
│   │   ├── kpdump.cpp          # 关键点/描述子 dump，用于 ARM-vs-x86 对拍
│   │   ├── simple_stitcher.cpp # 无 ONNX 的最小示例（保底可编译）
│   │   └── CMakeLists.txt
│   └── arm/                  # RK3588 板端
│       ├── xfeat_rknn.{h,cpp}  # XFeat RKNN 后端（接口与 x86 完全一致）
│       ├── xfeat_onnx.h        # shim，使 image_stitcher.cpp 零改动复用
│       ├── kernels.cl          # OpenCL kernels（运行时加载/编译）
│       ├── ocl_kernels.h/.cpp  # kernel 注册表与封装
│       ├── ocl_helpers.h       # OpenCL buffer/kernel 工具 + 二进制缓存
│       ├── rga_helpers.h       # RGA 2D 加速封装（cvtColor / resize）
│       ├── hw_accel.h          # 加速开关与能力探测
│       ├── convert_xfeat_rknn.py # ONNX -> RKNN
│       ├── toolchain-aarch64.cmake
│       └── CMakeLists.txt
├── opencv345_arm/            # 预置：OpenCV 3.4.5 aarch64 静态库
├── rk3588_sdk/               # 预置：npu/ rga/ gpu/ 头文件+运行时 .so
├── model/                    # xfeat.onnx + 双方向 .rknn + calib/
├── input/                    # 测试序列
└── deploy/                   # 板端可直接运行的整包
```

CLI 契约（必须支持，名字不能变，后续对拍依赖它们）：

```
image_stitcher [--xfeat|--sift|--orb] [--global|--grid]
  [--max-keypoints N] [--adaptive-kp N] [--no-adaptive-dof]
  [--seam-method off|greedy|voronoi|dp|dijkstra|gc] [--seam-gate F]
  [--warp planar|cylindrical] [--multiband|--no-multiband]
  [--cpu-only|--no-rga|--no-gpu|--no-npu] [--repeat N] [--profile]
  <img1> <img2> ... <imgN>
```
输出固定为 `<首图目录>/output/panorama_<方法>.jpg` 与同名 `.png`。

---

## 三、分阶段实施计划（每阶段都是一个“下一个”指令）

### P0 最小可用拼接（打地基）
**做**：读 N 张图 → SIFT/ORB 提特征 → BFMatcher + ratio test → `findHomography(RANSAC)` 链式到参考图 → `warpPerspective` 到画布 → 求和平均 → 存 jpg+png。
**验收**：`input/parterre_8` 8 张能出一张无严重错位的全景；画布尺寸合理；程序不崩。
**这一阶段故意不做**：曝光、接缝、feather、Poisson、自适应 DOF。先把“能跑”钉死。

### P1 自适应 DOF 模型选择（防拉伸）
**问题**：平移序列用 8-DOF 单应会拟合噪声，整图被拉歪；固定 2-DOF 又盖不住带旋转的对。
**做**：每对图同时拟合 translation(2)/similarity(4)/affine(6)/fullH(8)，按 RANSAC **内点**上的重投影误差选择：
- 默认选**最低自由度**；full H 只有在 err 同时领先最优约束模型 **>10% 且 >3px** 时才保留；
- 多个模型误差在容差 2px 内并列时，取自由度最少的；
- 约束模型必须在 RANSAC 内点上拟合（原始匹配集 50~70% 是离群点，会污染中位数）。
**开关**：`--no-adaptive-dof`。
**验收**：parterre_8 全部退化到 translation，各图 footprint 一致；真旋转序列（含 10°+ 旋转的对）仍稳定保留 full H，不被误伤。

### P2 亚像素相位精修（消整像素重影）
**问题**：低纹理对 RANSAC 残差小，但残留 2~3px 整像素错位，表现为高对比边缘的双线重影。
**做**：每对 H 定完后，**仅当 H 是刚性平移型**（|b|,|c|<0.02 且 |a-d|<0.04 且 a,d∈(0.5,1.5)）时，在重叠区用 `cv::phaseCorrelate`（汉宁窗）测残余平移，折进 H。
- 判据用 **edge_err**：只在 `overlap ∩ (Sobel 梯度>30)` 的像素上算 mean|diff|，而不是全 overlap 均值（大面积草地会把重影平均掉）。
- 符号有歧义，±两个方向都试，**仅当 edge_err 真的下降**才采纳；位移限幅 ±6px。
- 开关 `NO_PHASE_REFINE=1`。
**验收**：典型案例 edge_err 20.9→3.9，p99 107→14；真视差/仿射对自动跳过（两向都不改善）。

### P3 浮动参考系 gauge fixing（消累积漂移）
**问题**：链式 H 共轭累积尺度/旋转漂移，最远图被拉大 13%；参考图被硬钉死会把整体摆歪。
**做**（仅平面通道）：①所有 H_to_ref 的 |det| 线性尺度取几何平均归一；②对所有 warp 后角点做 PCA 取主轴（限 ±45°）摆正，以图像集质心为支点。
**关键**：只左乘一个全局 M，**不改相对 H**，因此对齐质量零损失。
**验收**：最远图不再被放大；全景整体水平。

### P4 曝光补偿（重叠区均值，链式传递）
**问题**：全图均值匹配在内容构成差异大时失真（一张树多、一张天多）。
**做**：与参考图的重叠区 mask 内求均值差 → 纯亮度 offset（无增益，避免 clamp 失稳，三通道同 offset）；与参考图无重叠（<500px）的图沿相邻图链式累加推进到两侧；邻居也无重叠才退回全图均值。
**日志**必须区分三条路径：`overlap-region vs ref` / `chained via neighbor` / `FALLBACK whole-image mean`。
**验收**：接缝两侧无整段亮度跳变。

### P5 Dijkstra 接缝切割 + 自适应 feather
**做**：
1. 只对高错位对（mean|diff| > seam-gate，默认 17）切缝：在重叠区造灰度差代价图，**逐行 Dijkstra** 找从上到下的最小代价路径（垂直缝），切完后按缝重新分配 cover mask（缝左归左图、缝右归右图）。
2. **feather 必须自适应**：`FEATHER(y) = clamp(2.0 × diff(y), 3, 80)`——对齐好的行 3px 近硬切，错位大的行放宽到 80px 把跳变摊成渐变。
**方法选型**：greedy/voronoi/dp/dijkstra/gc 都实现过，dijkstra 最优；GraphCut 因负边权断言淘汰，dp 与 dijkstra 同框架但非全局最优。
**验收**：用脚本沿缝左右各 10px 统计跨缝亮度跳变（mean/median/p90/p99/max）。硬切基线 mean 19.8 / median 13.2 → 本阶段应有明显下降。

### P6 距离场加权混合
**做**：每图权重 = 自身 cover mask 的距离变换（`DIST_L2, mask=3`），重叠区按“离各自边界多远”分配。
**关键优化（务必一开始就这么做）**：混合前把权重**预归一化** `weight_i = dist_i / Σⱼ dist_j`，使 Σweight==1，从而 blend 不需要每 pass 读写 wsum、也不需要在最后做除法。
**验收**：重叠区无硬边、无棋盘伪影。

### P7 Poisson ROI 曝光平衡
**做**：切缝时把缝 bbox±60px 记为 ROI，全部混合后，对每个 ROI 解 Dirichlet 泊松（src=保留原图，dst=已混合结果），重解低频亮度场，消除“补丁感”。
**必须记住的语义**：泊松只解 mask **严格内部**；mask 外、ROI 边缘、四邻出 mask 的像素一律 **Dirichlet 钉到 dst**。否则会取到 mask 外黑像素当邻居 → RHS 尖峰 → 缝端 1~2px 亮暗轮廓。
**依赖关系**：feather 必须先把内容错位摊平，Poisson 才成立（硬切+Poisson 会过冲）。两者是一套，不是一个可选项。
**验收**：与目标 `cv::seamlessClone` 结果对比 `mean|d| < 2`、`max < 100`。

### P8 XFeat 特征后端（x86 ONNX）
**做**：实现 `XFeatOnnx` 类，接口与后续 RKNN 版一致：`detectAndCompute(img) -> (keypoints, descriptors)`。预处理灰度、长边>1000 等比降采样（防 OOM）、resize 到固定尺寸、[0,1] 归一化；关键点回映原图坐标；描述子 L2 归一化。
**选 XFeat 的理由**：比 SIFT 快 20 倍、关键点分布均匀、对 NPU 友好。


### P9 柱面投影通道（旋转场景专用，默认关）
**做**：`--warp cylindrical` 时走 `HomographyBasedEstimator + BundleAdjusterReproj`（只 refine 共享焦距）估 R，每图 warper 喂完整内参 K（含 ppx/ppy），绕过 gauge fixing。
**必须加三级防线**：单步 >25° 跳变 → common-axis 重合成；多步跳变 → tx-increment yaw 重建；仍病态 → identity 平铺兜底。BA 失败/负焦距 → 链式 H 共轭 + PCA 公共轴 fallback。
**适用域（重要）**：平移序列**绝对不要**用柱面——柱面会把 tx 误读成旋转，视差无法被 R 吸收，overlap alignment 恶化 3~10 倍。

### P10 ARM 移植（RKNN + RGA + OpenCL）
分四小步，每步都要板端日志证据：
1. **RGA**：`im2d` 做 cvtColor/resize，替换 CPU 预处理，加速 3~5 倍。
2. **RKNN**：`rknn_init → rknn_set_core_mask(CORE_0_1_2) → rknn_query(IN_OUT_ATTR)`，**输入 FLOAT32 + NHWC**（用 NCHW 会静默全零！），输出 `want_float=1`。运行时从 `RKNN_QUERY_INPUT_ATTR` 读输入形状，任意模型尺寸免重编译。
3. **NPU 三核并行**：建 3 个 context 分别 pin 到 CORE_0/1/2，3 个线程并行喂图 → ceil(n/3) 加速。输出名 `feats/keypoints/heatmap` 按名取索引，取不到再按 0/1/2 顺序兜底。
4. **OpenCL**：warp → JFA 距离变换 → blend 累积 → 泊松 SOR，逐条上 GPU，每条都带 CPU 回退。
**验收**：板端 4 图整链路跑通；`[OCL] initialized: Mali-G610`、`kernels.cl compiled OK`、H 矩阵与 x86 逐位一致（overlap align 差 <0.1px）。

### P11 稳态零拷贝渲染（30+ FPS 的关键）
**目标**：首帧做完全部几何/权重/泊松的“重活”，稳态帧只重算像素。
**缓存**：H_to_ref、画布尺寸、T 矩阵、cover/dist mask、Hinv、裁剪矩形、泊松 gain。
**不变量（核心约束）**：固定机位下稳态帧输出必须与首帧**逐像素相同**（`mean|d|=0, max=0`）。任何“首帧做了、稳态没做”的步骤都会破坏它。
**必做优化**：
- 曝光 offset **折进 warp kernel 参数**（省一次独立 stage，板端 ~10ms/帧）；
- blend 权重预归一化（P6 已做）；
- accum 首 pass `is_init=1` 直写，免每帧清零；
- 源图 GPU buffer 常驻，免每帧 create/release；
- 泊松 gain buffer 常驻，稳态只跑 `poisson_gain_add` 回放。
**诊断工具（必须有）**：`PASS_DIAG=1` 跑 `--repeat N`，逐像素比对首帧 vs 第 N 帧，打印 `mean|d| / max / n(>1) / n(>8) / bigdiff_col_range`。`bigdiff_col_range` 能直接定位是哪条缝出问题。
**验收**：`mean|d|=0 max=0`；板端 6 图稳态 ~32ms/帧（warp ~12 + blend ~12 + gain replay ~9 + readback ~2）。

### P12 裁掉黑边（最大内接轴对齐矩形）
**做**：**不要用 RGB 反推黑边**（会把照片里真实的黑物体当黑边）。用**纯几何**的 cover_masks 并集当有效区，然后求“最大全有效轴对齐矩形”（O(rows×cols) 单调栈直方图算法）。
**验收**：结果四边平行画布、内部无黑，内容零丢失；能与 mask 可视化图对上。

---

## 四、全局验收指标（照这张表打勾）

| 指标 | 目标 |
|---|---|
| 重叠区对齐误差（parterre_8 相邻对） | ~14.2 / 12.0 / 13.2 px 量级，x86 与 ARM 差 <0.5px |
| 亚像素精修后 edge_err | 20.9 → 3.9 量级；p99 107 → 14 |
| 跨缝亮度跳变（W=10, mean/median） | 硬切 19.8/13.2 → feather+Poisson 15.4/7.5 |
| GPU 泊松 vs seamlessClone | mean\|d\| < 2, max < 100 |
| 稳态 vs 首帧 | 逐像素相同（PASS_DIAG mean=0 max=0） |
| 板端性能 | 首帧 ~4.4s；稳态 ~32ms / 31 FPS；CPU 4~5%、GPU 83% |
| ARM vs x86 H 一致性 | 逐位一致；曾有 4px 漂移，由 P2 相位精修修正 |

---

## 五、已否决方向（写进 prompt，防止 AI 走回头路）

| 方案 | 为什么否掉 |
|---|---|
| SIFT 替代 XFeat | 个别缝精度略高，但慢 20 倍、footprint 不均匀、NPU 不友好 |
| mesh / 刚性链 warp | 观感不达标，用户明确否决 |
| 多频带（拉普拉斯金字塔）作主混合 | 只能摊亮度，对内容错位无效，还会在每对边界引入新的 L2-L4 缝 |
| 局部曝光平衡作为选缝依据 | 与全局重叠区补偿冲突，已实现后回退 |
| 硬切 + Poisson（无 feather） | 边界条件被内容错位污染，过冲，观感差 |
| waveCorrect 波形矫正 | 平面通道是 H 链，没有显式 R；从 H 反解的 R 是垃圾；接 detail::R 流程要放弃全部 H 链积累，代价远超收益 |
| 半分辨率距离场种子 | 覆盖边界会出 0 权重棋盘，叠缝端写纯黑 → 锯齿黑边；必须全分辨率 JFA |

---

## 六、踩坑清单（AI 大概率会踩，提前喂）

1. **`ocl_kernels.h` 的 `all_names` 是唯一 kernel 注册表**。新增 kernel 忘了加进 `all_names` → `build_kernel()` 恒返回 null 且**不报错** → 整段功能静默失效（曾导致泊松回放“上线起从未执行过”）。
2. **RKNN 输入必须 NHWC**。传 NCHW 不报错，但输出全零。
3. **OpenCV `MatExpr` 陷阱**：`cv::Mat_<double>(3,3) << ...` 再 `* H` 会触发 checkOperandsExist 崩溃；`(g1f>10) & (g2f>10)` 这种比较链也会崩。用 `Mat::eye` + `at<double>` 逐项赋值、用 `cv::compare` + `cv::bitwise_and` 显式 materialize。
4. **ROI 必须 clone**：`output = output(r).clone()`，否则返回的 Mat 引用底层缓冲，后续 resize/释放会悬空。
5. **seamlessClone 越界断言**：它内部会把 mask bbox 平移到 p 为中心再取 dst 子区，所以窗口要扩 PAD=40 且 p 取 mask bbox 中心。
6. **OpenCL kernel 二进制缓存**：把 JIT 后的机器码 + `.cl` 源码的 64 位 FNV-1a hash 存 `kernels.cl.bin`，下次 hash 匹配直接 `clCreateProgramWithBinary`（冷启动省 ~1.7s）。hash 不匹配或 `CL_INVALID_BINARY` 必须自动回退 JIT，绝不使用旧机器码。
7. **ELF SONAME**：链接器记录的是库的 `DT_SONAME` 而不是文件名。`libOpenCL.so` 与 `libmali-*.so` 可以字节相同、SONAME 都是 `libmali.so.1`，因此删掉 `libOpenCL.so` 不影响运行（NEEDED 里没有它）。
8. **交叉编译只发布 strip 后的二进制**，更新部署目录前先 `cp -a` 备份旧版做回滚。
9. **改 shape 必须同步**：模型固定输入 H/W 必须是 32 的倍数；改模型尺寸要同步 C++ 侧 `fixed_h/fixed_w`。
10. **Windows 控制台是 GBK**：中文日志/文件名在终端会显示乱码，判断文件是否存在要用 `ls`/`Glob`，不要被乱码误导。

---

## 七、驱动话术（你实际怎么指挥）

### 起步
```
读一下我给你的《从零指挥 AI 重建本项目》文档，然后开始 P0。
工作目录：E:\项目复现。测试数据在 input/parterre_8。
每完成一个阶段停下来等我指令，不要自动往下做。
```

### 阶段推进（模板）
```
做 P<n>：<阶段名>。
约束：<本阶段必须遵守的 1~2 条硬约束>。
验收：<本阶段的量化指标，从文档第四节抄>。
先给方案再动手，方案里必须说明“怎么 A/B”和“怎么量化”。
```

### 调 bug（模板）
```
现象：<具体症状 + 复现命令>。
已经排除：<你验证过的>。
不要改无关代码；先定位根因给出证据，再改。
```

### 性能优化（模板）
```
当前 <阶段> 耗时 <X>ms，目标 <Y>ms。
先测：给出分段计时（--profile）定位到具体 kernel/stage。
只改这一段，改完必须 PASS_DIAG 逐像素一致（稳态路径）且该段计时下降。
```

### 对拍（模板）
```
同一组输入，x86 与板端各跑一次，用 kpdump 逐点比对关键点/描述子，
再比对最终 H 与 overlap 对齐误差。差异 >0.5px 就停下来分析，不要先改算法。
```

---

## 八、给 AI 的“红线”

- 不许为了让它“跑起来”而关掉校验/跳步骤（例如为了让 PASS_DIAG 通过而跳过比对）。
- 不许把两个不相关的优化塞进同一次改动。
- 不许在没量化数据的情况下宣称“效果更好”。
- 稳态路径的新增逻辑，必须同时证明 `PASS_DIAG` 仍然是 `mean=0 / max=0`。
- 板端 GPU 路径必须保留 CPU 回退，且回退路径也要能跑通。
- 任何“看起来在跑、实际没跑”的静默失败（null kernel、全零输出、被忽略的 env）都是最高优先级 bug。
