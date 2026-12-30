package examples

// Temporary end-to-end verification: run the exported OBB ONNX through the Go
// engine and dump JSON detections for comparison against ultralytics .pt.
// Usage:
//   OBB_MODEL_PATH=... OBB_RESULT_JSON=... go test -run TestOBBExportVerify_TMP -v ./examples

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/yolov11"
	"github.com/up-zero/gotool/imageutil"
)

func TestOBBExportVerify_TMP(t *testing.T) {
	modelPath := os.Getenv("OBB_MODEL_PATH")
	if modelPath == "" {
		t.Skip("OBB_MODEL_PATH not set")
	}
	cfg := yolov11.DefaultOBBConfig()
	cfg.ModelPath = modelPath
	cfg.OnnxRuntimeLibPath = "../../lib/onnxruntime.dll"

	engine, err := yolov11.NewOBBEngine(cfg)
	if err != nil {
		t.Fatalf("init engine: %v", err)
	}
	defer engine.Destroy()

	img, err := imageutil.Open("./ship.jpg")
	if err != nil {
		t.Fatalf("open image: %v", err)
	}
	results, err := engine.Predict(img)
	if err != nil {
		t.Fatalf("predict: %v", err)
	}

	type det struct {
		ClassID int      `json:"class_id"`
		Score   float32  `json:"score"`
		Corners [][2]int `json:"corners"`
		Angle   float32  `json:"angle"`
	}
	dets := make([]det, 0, len(results))
	for _, r := range results {
		var cs [][2]int
		for _, c := range r.Corners {
			cs = append(cs, [2]int{c.X, c.Y})
		}
		dets = append(dets, det{ClassID: r.ClassID, Score: r.Score, Corners: cs, Angle: r.Angle})
	}

	out := os.Getenv("OBB_RESULT_JSON")
	if out == "" {
		out = "obb_go_result.json"
	}
	data, err := json.MarshalIndent(dets, "", "  ")
	if err != nil {
		t.Fatalf("json: %v", err)
	}
	if err := os.WriteFile(out, data, 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	fmt.Printf("go detections: %d -> %s\n", len(dets), out)
}
