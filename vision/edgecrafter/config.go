package edgecrafter

import (
	"image"

	"github.com/DavidSche/raven-onnxruntime/internal/modelpath"
	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision"
)

// Config holds engine initialization parameters for EdgeCrafter models.
type Config struct {
	ModelPath          string
	OnnxRuntimeLibPath string

	ConfThreshold float32
	IOUThreshold  float32
	MaskThreshold float32

	InputSize     int
	NumClasses    int
	MaxDetections int

	// Pose-specific
	NumBodyPoints int
	NumSelect     int

	DynamicBatch      bool
	UseCuda           bool
	UseCoreML         bool // (optional) enable CoreML (macOS GPU/ANE)
	NumThreads        int
	EnableCpuMemArena bool
	ApiVersion        ort.ApiVersion
	PreprocessConfig  vision.PreprocessConfig
}

// DefaultConfig returns default configuration.
func DefaultConfig() Config {
	return Config{
		OnnxRuntimeLibPath: ort.DefaultLibraryPath(),
		PreprocessConfig:   vision.DefaultImageNetPreprocessConfig(),
		ConfThreshold:      0.5,
		IOUThreshold:       0.45,
		MaskThreshold:      0.5,
		InputSize:          0,
		NumClasses:         80,
		MaxDetections:      300,
		NumBodyPoints:      17,
		NumSelect:          60,
	}
}

// DefaultDetConfig returns default detection configuration.
func DefaultDetConfig() Config {
	cfg := DefaultConfig()
	cfg.ModelPath = modelpath.ModelPath("ecdet", modelpath.EdgeCrafterDetFile)
	return cfg
}

// DefaultSegConfig returns default segmentation configuration.
func DefaultSegConfig() Config {
	cfg := DefaultConfig()
	cfg.ModelPath = modelpath.ModelPath("ecdet", modelpath.EdgeCrafterSegFile)
	return cfg
}

// DefaultPoseConfig returns default pose configuration.
func DefaultPoseConfig() Config {
	cfg := DefaultConfig()
	cfg.ModelPath = modelpath.ModelPath("ecdet", modelpath.EdgeCrafterPoseFile)
	cfg.NumClasses = 2
	return cfg
}

// DetResult holds object detection result.
type DetResult struct {
	ClassID int
	Score   float32
	Box     image.Rectangle
}

// SegResult holds instance segmentation result.
type SegResult struct {
	ClassID int
	Score   float32
	Box     image.Rectangle
	Mask    *image.Gray
}

// KeyPoint holds a single keypoint.
//
// Model limitation: the EdgeCrafter pose ONNX graph exposes only class logits
// and keypoint coordinates, not independent per-keypoint confidences. Score is
// therefore the associated query's object/class score repeated for every
// keypoint in the PoseResult; consumers must not treat it as a per-keypoint
// confidence or filter individual keypoints with it.
type KeyPoint struct {
	X, Y  int
	Score float32
}

// PoseResult holds pose estimation result. Score is the query object/class
// score; KeyPoints share that score because the exported graph has no
// per-keypoint confidence output.
type PoseResult struct {
	ClassID   int
	Score     float32
	Box       image.Rectangle
	KeyPoints []KeyPoint
}
