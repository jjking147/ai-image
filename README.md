# 多图实时全景拼接系统（Windows x86_64 / RK3588 ARM 双平台同源）

按 `docs/AI重建项目Prompt.md` 从零分阶段实现（P0..P12）。

## 构建（x86_64 Windows MinGW）

```bash
./build.sh x86
```

## 运行（CLI 契约）

```bash
./cpp/x86_64/build/image_stitcher [--xfeat|--sift|--orb] [--global|--grid] \
  [--max-keypoints N] [--adaptive-kp N] [--no-adaptive-dof] \
  [--seam-method off|greedy|voronoi|dp|dijkstra|gc] [--seam-gate F] \
  [--warp planar|cylindrical] [--multiband|--no-multiband] \
  [--cpu-only|--no-rga|--no-gpu|--no-npu] [--repeat N] [--profile] \
  <img1> <img2> ... <imgN>
```

输出固定写入 `<首图目录>/output/panorama_<方法>.jpg` 与同名 `.png`。
