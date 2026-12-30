package eval

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// BenchItem is one item of bench200/manifest.json. Coordinates are original
// image pixels (xyxy), as produced by the M1 review manifest.
type BenchItem struct {
	ID            int            `json:"id"`
	File          string         `json:"file"`
	W             int            `json:"w"`
	H             int            `json:"h"`
	GT            [][4]float64   `json:"gt"`
	Pred          [][4]float64   `json:"pred"`
	GTCount       int            `json:"gt_count"`
	PredCount     int            `json:"pred_count"`
	PF            []int          `json:"pf"`
	VLCountAnswer int            `json:"vl_count_answer"`
	Qwen7BCount   int            `json:"qwen7b_count"`
	Scene         string         `json:"scene"`
	Priority      bool           `json:"priority"`
	Cls           map[string]any `json:"cls"`
	VL            map[string]any `json:"vl"`
}

// LoadBenchManifest loads bench200/manifest.json (a JSON array of 200 items).
func LoadBenchManifest(path string) ([]BenchItem, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("eval: read bench manifest %s: %w", path, err)
	}
	var items []BenchItem
	if err := json.Unmarshal(data, &items); err != nil {
		return nil, fmt.Errorf("eval: parse bench manifest %s: %w", path, err)
	}
	if len(items) == 0 {
		return nil, fmt.Errorf("eval: bench manifest %s is empty", path)
	}
	for i := range items {
		if items[i].File == "" || items[i].W <= 0 || items[i].H <= 0 {
			return nil, fmt.Errorf("eval: bench manifest item %d has invalid file/image size", i)
		}
		if items[i].GTCount == 0 && len(items[i].GT) > 0 {
			items[i].GTCount = len(items[i].GT)
		}
	}
	return items, nil
}

// ResolveBenchImage finds the image file for a bench manifest item under either
// <root>/images/<file> or <root>/<file>.
func ResolveBenchImage(root, file string) (string, error) {
	candidates := []string{
		filepath.Join(root, "images", file),
		filepath.Join(root, file),
	}
	for _, p := range candidates {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p, nil
		}
	}
	return "", fmt.Errorf("eval: bench image %q not found under %s/images or %s", file, root, root)
}

// YOLOBox is one parsed YOLO label line.
type YOLOBox struct {
	Class int        `json:"class"`
	Box   [4]float64 `json:"box"`
}

// ParseYOLOLabels parses a YOLO txt label file and converts normalized
// cx,cy,w,h boxes to pixel xyxy using the image dimensions.
func ParseYOLOLabels(data []byte, imgW, imgH int) ([]YOLOBox, error) {
	if imgW <= 0 || imgH <= 0 {
		return nil, fmt.Errorf("eval: invalid image size %dx%d for YOLO labels", imgW, imgH)
	}
	var out []YOLOBox
	sc := bufio.NewScanner(strings.NewReader(string(data)))
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 5 {
			return nil, fmt.Errorf("eval: YOLO label line %d has %d fields (want 5)", lineNo, len(fields))
		}
		cls, err := strconv.Atoi(fields[0])
		if err != nil {
			return nil, fmt.Errorf("eval: YOLO label line %d class %q: %w", lineNo, fields[0], err)
		}
		var vals [4]float64
		for i := 0; i < 4; i++ {
			vals[i], err = strconv.ParseFloat(fields[1+i], 64)
			if err != nil {
				return nil, fmt.Errorf("eval: YOLO label line %d value %q: %w", lineNo, fields[1+i], err)
			}
		}
		xc, yc, bw, bh := vals[0], vals[1], vals[2], vals[3]
		x1 := (xc - bw/2) * float64(imgW)
		y1 := (yc - bh/2) * float64(imgH)
		x2 := (xc + bw/2) * float64(imgW)
		y2 := (yc + bh/2) * float64(imgH)
		out = append(out, YOLOBox{Class: cls, Box: [4]float64{x1, y1, x2, y2}})
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("eval: scan YOLO labels: %w", err)
	}
	return out, nil
}

// LoadYOLOLabelFile reads and parses one label file.
func LoadYOLOLabelFile(path string, imgW, imgH int) ([]YOLOBox, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("eval: read YOLO label %s: %w", path, err)
	}
	boxes, err := ParseYOLOLabels(data, imgW, imgH)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return boxes, nil
}

// LabelPathForImage returns <labelsDir>/<stem>.txt for an image path.
func LabelPathForImage(labelsDir, imagePath string) string {
	base := filepath.Base(imagePath)
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)
	return filepath.Join(labelsDir, stem+".txt")
}

// DatasetStats summarizes a detection dataset's realized contents.
type DatasetStats struct {
	Images        int     `json:"images"`
	Instances     int     `json:"instances"`
	EmptyGT       int     `json:"empty_gt"`
	MissingLabels int     `json:"missing_labels"`
	MinW          int     `json:"min_w"`
	MaxW          int     `json:"max_w"`
	MinH          int     `json:"min_h"`
	MaxH          int     `json:"max_h"`
	MinInstances  int     `json:"min_instances"`
	MaxInstances  int     `json:"max_instances"`
	MeanInstances float64 `json:"mean_instances"`
}

// Accumulate adds one image's dimensions and GT box count into the stats.
// EmptyGT is incremented when boxes == 0.
func (s *DatasetStats) Accumulate(w, h, boxes int) {
	if s.Images == 0 {
		*s = DatasetStats{MinW: w, MaxW: w, MinH: h, MaxH: h, MinInstances: boxes, MaxInstances: boxes}
	} else {
		if w < s.MinW {
			s.MinW = w
		}
		if w > s.MaxW {
			s.MaxW = w
		}
		if h < s.MinH {
			s.MinH = h
		}
		if h > s.MaxH {
			s.MaxH = h
		}
		if boxes < s.MinInstances {
			s.MinInstances = boxes
		}
		if boxes > s.MaxInstances {
			s.MaxInstances = boxes
		}
	}
	s.Images++
	s.Instances += boxes
	if boxes == 0 {
		s.EmptyGT++
	}
	s.MeanInstances = float64(s.Instances) / float64(s.Images)
}

// Round2 rounds to two decimals for compact JSON reports.
func Round2(v float64) float64 {
	return math.Round(v*100) / 100
}

// ListImageFiles returns sorted image basenames in dir (jpg/jpeg/png,
// case-insensitive), matching the reference dataset loader.
func ListImageFiles(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("eval: read images dir %s: %w", dir, err)
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext == ".jpg" || ext == ".jpeg" || ext == ".png" {
			out = append(out, e.Name())
		}
	}
	sort.Strings(out)
	return out, nil
}
