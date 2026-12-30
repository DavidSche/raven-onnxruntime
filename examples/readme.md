`examples/` 下的对比测试已统一为：

- 使用仓库根目录 `models/` 作为唯一模型源目录
- 使用 `RAVEN_MODELS_DIR` 和 `RAVEN_ORT_LIB_PATH` 覆盖模型与 ONNX Runtime 路径
- 将对比图、CSV、视频等输出写入 `artifacts/benchmarks/`

## 对比测试

### `TestCompareYOLO26VsRFDETR`
- 扫描 `examples/` 目录下的图片
- 对每张图片分别做 YOLO26 / RF-DETR 推理
- 生成对比表和叠加图到 `artifacts/benchmarks/compare/`

### `TestCompareYOLO26VsRFDETRSingleImage`
- 对 `test.png` 做单图对比
- 输出延迟和检测结果
- 保存叠加图到 `artifacts/benchmarks/compare_single.jpg`

### `TestCompareYOLO26VsRFDETRBenchmark`
- 进行 warmup + 正式推理
- 输出平均延迟、FPS、错误数

## 视频对比

### `TestCompareYOLO26VsRFDETRVideo`
- 从视频文件提取帧并批量推理
- 重新编码输出到 `artifacts/benchmarks/video/`

### `TestCompareYOLO26VsRFDETRVideoStream`
- 使用 `ffmpeg image2pipe` 流式处理
- 重新编码输出到 `artifacts/benchmarks/video/`

## 运行前提

- `ffmpeg` 已安装并可在 `PATH` 中调用
- `models/` 下存在对应模型文件
- 需要的 `onnxruntime` 动态库可通过 `RAVEN_ORT_LIB_PATH` 指定
