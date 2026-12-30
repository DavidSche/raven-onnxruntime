package sam3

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
	LabelBackground Label = 0
	LabelForeground Label = 1
	LabelNegBox     Label = 0
	LabelPosBox     Label = 1
)

const (
	inputSize     = 1008
	maskThreshold = 0.0
	textSeqLen    = 32
	padTokenId    = 49407
)

type Point struct {
	X, Y  float32
	Label Label
}

// Config SAM3 模型配置
type Config struct {
	// ModelPath 模型包目录路径 (包含 manifest.json 和 ONNX 子模型)
	ModelPath          string
	OnnxRuntimeLibPath string

	UseCuda bool

	UseCoreML         bool // (optional) enable CoreML (macOS GPU/ANE)
	NumThreads        int
	EnableCpuMemArena bool
	ApiVersion        ort.ApiVersion
}

// DefaultConfig returns default configuration
func DefaultConfig() Config {
	return Config{
		OnnxRuntimeLibPath: ort.DefaultLibraryPath(),
		ModelPath:          modelpath.ModelPath("sam3"),
	}
}

// resolveSubModelPaths 从 manifest.json 解析子模型路径；没有 manifest 时回退到
// 模型包目录内已知文件名（同时兼容 sam3_* 与 sam31_* 命名），并显式报告缺失。
func (c *Config) resolveSubModelPaths() (visionPath, textPath, decoderPath string, err error) {
	mf, loadErr := manifest.Load(c.ModelPath)
	if loadErr == nil {
		visionPath = mf.SubModelPath(c.ModelPath, "vision_encoder")
		if visionPath == "" {
			return "", "", "", fmt.Errorf("manifest %q missing sub-model %q", filepath.Join(c.ModelPath, "manifest.json"), "vision_encoder")
		}
		textPath = mf.SubModelPath(c.ModelPath, "text_encoder")
		if textPath == "" {
			return "", "", "", fmt.Errorf("manifest %q missing sub-model %q", filepath.Join(c.ModelPath, "manifest.json"), "text_encoder")
		}
		decoderPath = mf.SubModelPath(c.ModelPath, "decoder")
		if decoderPath == "" {
			return "", "", "", fmt.Errorf("manifest %q missing sub-model %q", filepath.Join(c.ModelPath, "manifest.json"), "decoder")
		}
		return visionPath, textPath, decoderPath, nil
	}
	visionPath, err = pickExistingFile(
		filepath.Join(c.ModelPath, "sam3_image_encoder.onnx"),
		filepath.Join(c.ModelPath, "sam31_vision_encoder.onnx"),
	)
	if err != nil {
		return "", "", "", fmt.Errorf("resolve vision encoder model: %w", err)
	}
	textPath, err = pickExistingFile(
		filepath.Join(c.ModelPath, "sam3_language_encoder.onnx"),
		filepath.Join(c.ModelPath, "sam31_text_encoder.onnx"),
	)
	if err != nil {
		return "", "", "", fmt.Errorf("resolve text encoder model: %w", err)
	}
	decoderPath, err = pickExistingFile(
		filepath.Join(c.ModelPath, "sam3_decoder.onnx"),
		filepath.Join(c.ModelPath, "sam31_decoder.onnx"),
	)
	if err != nil {
		return "", "", "", fmt.Errorf("resolve decoder model: %w", err)
	}
	return visionPath, textPath, decoderPath, nil
}

func pickExistingFile(candidates ...string) (string, error) {
	for _, path := range candidates {
		if info, statErr := os.Stat(path); statErr == nil && !info.IsDir() {
			return path, nil
		}
	}
	return "", fmt.Errorf("none of the candidate files exists: %v", candidates)
}
