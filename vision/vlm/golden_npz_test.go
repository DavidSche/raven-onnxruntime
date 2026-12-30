package vlm_test

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// goldenArray is one little-endian float32 NPY member inside a golden NPZ.
type goldenArray struct {
	Data  []float32
	Raw   []byte // exact NPY payload bytes (C-order little-endian float32)
	Shape []int
}

func parseNPYFloat32(t *testing.T, name string, raw []byte) goldenArray {
	t.Helper()
	const magic = "\x93NUMPY"
	if len(raw) < 10 || string(raw[:6]) != magic {
		t.Fatalf("%s: bad NPY magic", name)
	}
	major := raw[6]
	var headerLen, dataStart int
	switch major {
	case 1:
		headerLen = int(binary.LittleEndian.Uint16(raw[8:10]))
		dataStart = 10 + headerLen
	case 2, 3:
		if len(raw) < 12 {
			t.Fatalf("%s: truncated NPY v%d header", name, major)
		}
		headerLen = int(binary.LittleEndian.Uint32(raw[8:12]))
		dataStart = 12 + headerLen
	default:
		t.Fatalf("%s: unsupported NPY version %d", name, major)
	}
	if dataStart > len(raw) {
		t.Fatalf("%s: NPY header length %d exceeds file size %d", name, headerLen, len(raw))
	}
	headerStart := dataStart - headerLen
	header := string(raw[headerStart:dataStart])
	if !strings.Contains(header, "'descr': '<f4'") {
		t.Fatalf("%s: unsupported NPY dtype header %q", name, header)
	}
	if strings.Contains(header, "'fortran_order': True") {
		t.Fatalf("%s: Fortran-order NPY unsupported", name)
	}
	shapeStart := strings.Index(header, "'shape': (")
	if shapeStart < 0 {
		t.Fatalf("%s: missing shape in NPY header %q", name, header)
	}
	shapeStart += len("'shape': (")
	shapeEndRel := strings.Index(header[shapeStart:], ")")
	if shapeEndRel < 0 {
		t.Fatalf("%s: unterminated shape in NPY header %q", name, header)
	}
	shapeStr := strings.TrimSpace(header[shapeStart : shapeStart+shapeEndRel])
	var shape []int
	if shapeStr != "" {
		for _, part := range strings.Split(shapeStr, ",") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			n, err := strconv.Atoi(part)
			if err != nil || n < 0 {
				t.Fatalf("%s: invalid shape component %q", name, part)
			}
			shape = append(shape, n)
		}
	}
	count := 1
	for _, d := range shape {
		count *= d
	}
	payload := raw[dataStart:]
	if len(payload) != count*4 {
		t.Fatalf("%s: payload bytes=%d want %d for shape %v", name, len(payload), count*4, shape)
	}
	data := make([]float32, count)
	for i := range data {
		data[i] = math.Float32frombits(binary.LittleEndian.Uint32(payload[i*4:]))
	}
	return goldenArray{Data: data, Raw: payload, Shape: shape}
}

func loadGoldenNPZ(t *testing.T, path string) map[string]goldenArray {
	t.Helper()
	zr, err := zip.OpenReader(path)
	if err != nil {
		t.Fatalf("open golden npz %s: %v", path, err)
	}
	defer func() { _ = zr.Close() }()
	out := make(map[string]goldenArray, len(zr.File))
	for _, f := range zr.File {
		if !strings.HasSuffix(f.Name, ".npy") {
			continue
		}
		name := strings.TrimSuffix(f.Name, ".npy")
		if name != "obj_pre_norm_hidden" && name != "vision_image_features" {
			continue // only the float32 comparison tensors are needed here
		}
		rc, err := f.Open()
		if err != nil {
			t.Fatalf("open %s in %s: %v", f.Name, path, err)
		}
		var buf bytes.Buffer
		if _, err := buf.ReadFrom(rc); err != nil {
			_ = rc.Close()
			t.Fatalf("read %s in %s: %v", f.Name, path, err)
		}
		_ = rc.Close()
		out[name] = parseNPYFloat32(t, name, buf.Bytes())
	}
	return out
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// float32RawLE returns the C-order little-endian float32 bytes of a slice,
// matching numpy ndarray.tobytes() on every host.
func float32RawLE(data []float32) []byte {
	raw := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	return raw
}

func goldenNPZPath(t *testing.T, goldenFile string) string {
	t.Helper()
	root := repoRoot(t)
	candidates := []string{
		filepath.Join(root, "..", "_vlm_m1", "golden", goldenFile),
		filepath.Join(root, "tools", "vlm_m1", "fixtures", goldenFile),
	}
	for _, p := range candidates {
		if _, err := os.Stat(p); err == nil {
			abs, err := filepath.Abs(p)
			if err == nil {
				return abs
			}
			return p
		}
	}
	return ""
}

func compareGoldenTensor(t *testing.T, name string, got, ref []float32, atol, rtol, scaleRtol, meanAtol, meanRtol, cosineMin float64) {
	t.Helper()
	if len(got) != len(ref) {
		t.Fatalf("%s length=%d want %d", name, len(got), len(ref))
	}
	if len(ref) == 0 {
		return
	}
	refMaxAbs := 0.0
	for _, v := range ref {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("%s reference contains non-finite value", name)
		}
		if a := math.Abs(float64(v)); a > refMaxAbs {
			refMaxAbs = a
		}
	}
	maxAbs := 0.0
	sumAbs := 0.0
	dot, normA, normB := 0.0, 0.0, 0.0
	maxExcess := 0.0
	for i := range ref {
		a := float64(got[i])
		b := float64(ref[i])
		if math.IsNaN(a) || math.IsInf(a, 0) {
			t.Fatalf("%s got contains non-finite value at %d", name, i)
		}
		diff := math.Abs(a - b)
		if diff > maxAbs {
			maxAbs = diff
		}
		sumAbs += diff
		limit := atol + rtol*math.Abs(b) + scaleRtol*refMaxAbs
		if limit > 0 && diff/limit > maxExcess {
			maxExcess = diff / limit
		}
		dot += a * b
		normA += a * a
		normB += b * b
	}
	meanAbs := sumAbs / float64(len(ref))
	meanLimit := meanAtol + meanRtol*refMaxAbs
	cosine := 1.0
	if normA > 0 && normB > 0 {
		cosine = dot / math.Sqrt(normA*normB)
	}
	t.Logf("%s parity: shape=%d ref_absmax=%.6g max_abs=%.6g mean_abs=%.6g cosine=%.12f max_excess_ratio=%.4f",
		name, len(ref), refMaxAbs, maxAbs, meanAbs, cosine, maxExcess)
	if maxExcess > 1.0001 {
		t.Fatalf("%s max error budget exceeded: max_abs=%.6g max_excess_ratio=%.4f (atol=%g rtol=%g scale_rtol=%g ref_absmax=%g)",
			name, maxAbs, maxExcess, atol, rtol, scaleRtol, refMaxAbs)
	}
	if meanAbs > meanLimit && meanLimit > 0 {
		t.Fatalf("%s mean_abs=%.6g exceeds mean limit %.6g", name, meanAbs, meanLimit)
	}
	if cosine < cosineMin {
		t.Fatalf("%s cosine=%.12f < %.12f", name, cosine, cosineMin)
	}
}
