package sam2

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/DavidSche/raven-onnxruntime/internal/modelpath"
	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision/manifest"
)

type Label int

const (
	LabelBackground  Label = 0 // background/exclude
	LabelForeground  Label = 1 // foreground/click
	LabelBoxTopLeft  Label = 2 // box top-left
	LabelBoxBotRight Label = 3 // box bottom-right
)

// mean and std constants
const (
	MeanG = 0.456
	MeanB = 0.406
	MeanR = 0.485

	StdG = 0.224
	StdB = 0.225
	StdR = 0.229
)

const (
	// inputSize is the long edge size of the input image
	inputSize = 1024
	// maskThreshold threshold
	maskThreshold = 0.0
)

type Point struct {
	X, Y  float32
	Label Label
}

// Config holds configuration options
type Config struct {
	// ModelPath 模型包目录路径 (包含 manifest.json 和 ONNX 子模型)
	ModelPath          string
	OnnxRuntimeLibPath string

	// optional parameters
	UseCuda           bool           // (optional) enable CUDA
	UseCoreML         bool           // (optional) enable CoreML (macOS GPU/ANE)
	NumThreads        int            // (optional) ONNX thread count, default determined by CPU cores
	EnableCpuMemArena bool           // (optional) enable ONNX memory pool
	ApiVersion        ort.ApiVersion // (optional) ONNX Runtime C API version, default ort.DefaultApiVersion
}

// DefaultConfig returns default configuration
func DefaultConfig() Config {
	return Config{
		OnnxRuntimeLibPath: ort.DefaultLibraryPath(),
		ModelPath:          modelpath.ModelPath("sam2"),
	}
}

// resolveSubModelPaths 从 manifest.json 解析子模型路径；没有 manifest 时回退到
// 模型包目录内的已知文件名（同时兼容 sam2_* 与导出的 vision_encoder /
// prompt_encoder_mask_decoder 命名），并显式报告缺失。
func (c *Config) resolveSubModelPaths() (encoderPath, decoderPath string, err error) {
	mf, loadErr := manifest.Load(c.ModelPath)
	if loadErr == nil {
		encoderPath = mf.SubModelPath(c.ModelPath, "image_encoder")
		if encoderPath == "" {
			return "", "", fmt.Errorf("manifest %q missing sub-model %q", filepath.Join(c.ModelPath, "manifest.json"), "image_encoder")
		}
		decoderPath = mf.SubModelPath(c.ModelPath, "mask_decoder")
		if decoderPath == "" {
			return "", "", fmt.Errorf("manifest %q missing sub-model %q", filepath.Join(c.ModelPath, "manifest.json"), "mask_decoder")
		}
		return encoderPath, decoderPath, nil
	}
	encoderPath, err = pickExistingFile(
		filepath.Join(c.ModelPath, "sam2_image_encoder.onnx"),
		filepath.Join(c.ModelPath, "vision_encoder.onnx"),
	)
	if err != nil {
		return "", "", fmt.Errorf("resolve encoder model: %w", err)
	}
	decoderPath, err = pickExistingFile(
		filepath.Join(c.ModelPath, "sam2_mask_decoder.onnx"),
		filepath.Join(c.ModelPath, "prompt_encoder_mask_decoder.onnx"),
	)
	if err != nil {
		return "", "", fmt.Errorf("resolve decoder model: %w", err)
	}
	return encoderPath, decoderPath, nil
}

func pickExistingFile(candidates ...string) (string, error) {
	for _, path := range candidates {
		if info, statErr := os.Stat(path); statErr == nil && !info.IsDir() {
			return path, nil
		}
	}
	return "", fmt.Errorf("none of the candidate files exists: %v", candidates)
}
