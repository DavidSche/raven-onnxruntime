package mrope

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("go.mod not found above %s", wd)
		}
		dir = parent
	}
}

func readJSON(t *testing.T, path string, out any) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("fixture %s unavailable: %v", path, err)
	}
	if err := json.Unmarshal(data, out); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
}

type mropeGolden struct {
	Description      string `json:"description"`
	SpatialMergeSize int    `json:"spatial_merge_size"`
	HF               struct {
		InputTypes   []int       `json:"input_types"`
		ImageGridTHW [][3]int    `json:"image_grid_thw"`
		Attention    []int       `json:"attention_mask"`
		PositionIDs  [][][]int64 `json:"position_ids"`
		Delta        [][]int64   `json:"delta"`
	} `json:"hf_case"`
	DecodeCheck struct {
		PrefillLen        int       `json:"prefill_len"`
		Delta             int64     `json:"delta"`
		AppendedPositions [][]int64 `json:"appended_positions"`
		Match             bool      `json:"match"`
	} `json:"decode_check"`
	SyntheticCases []struct {
		Name                   string    `json:"name"`
		GridTHW                [][]int   `json:"grid_thw"`
		SeqLen                 int       `json:"seq_len"`
		HfDelta                [][]int64 `json:"hf_delta"`
		EqualPositions         bool      `json:"equal_positions"`
		EqualDelta             bool      `json:"equal_delta"`
		MaxDiff                int       `json:"max_diff"`
		PostImageTextPositions [][]int64 `json:"post_image_text_positions"`
		ExpectedPostStart      *int      `json:"expected_post_image_start"`
	} `json:"synthetic_cases"`
}

func gridsFromTHW(t [][3]int) []Grid {
	out := make([]Grid, len(t))
	for i, g := range t {
		out[i] = Grid{g[0], g[1], g[2]}
	}
	return out
}

func boolMask(vals []int) []bool {
	out := make([]bool, len(vals))
	for i, v := range vals {
		out[i] = v != 0
	}
	return out
}

func TestMropeGoldenHFAndDecode(t *testing.T) {
	root := repoRoot(t)
	var golden mropeGolden
	readJSON(t, filepath.Join(root, "tools", "vlm_m0", "fixtures", "mrope_golden.json"), &golden)
	if golden.SpatialMergeSize != 2 {
		t.Fatalf("golden spatial_merge_size=%d", golden.SpatialMergeSize)
	}
	in := Input{
		TokenTypeIDs:     [][]int{golden.HF.InputTypes},
		ImageGrids:       gridsFromTHW(golden.HF.ImageGridTHW),
		AttentionMask:    [][]bool{boolMask(golden.HF.Attention)},
		SpatialMergeSize: golden.SpatialMergeSize,
	}
	out, err := Compute(in)
	if err != nil {
		t.Fatalf("Compute: %v", err)
	}
	if !reflect.DeepEqual(out.PositionIDs, golden.HF.PositionIDs) {
		t.Fatalf("position_ids mismatch: got shape [3][%d][%d] want golden", len(out.PositionIDs[0]), len(out.PositionIDs[0][0]))
	}
	if !reflect.DeepEqual(out.DeltaMatrix, golden.HF.Delta) {
		t.Fatalf("DeltaMatrix=%v want %v", out.DeltaMatrix, golden.HF.Delta)
	}
	if len(out.PositionDeltas) != 1 || out.PositionDeltas[0] != golden.HF.Delta[0][0] {
		t.Fatalf("PositionDeltas=%v want %d", out.PositionDeltas, golden.HF.Delta[0][0])
	}

	dc := golden.DecodeCheck
	if !dc.Match {
		t.Fatal("golden decode_check.match is false")
	}
	if len(dc.AppendedPositions) != 3 {
		t.Fatalf("decode appended positions channels=%d", len(dc.AppendedPositions))
	}
	steps := len(dc.AppendedPositions[0])
	for i := 0; i < steps; i++ {
		pos, err := DecodePositions(dc.PrefillLen+i, []int64{dc.Delta})
		if err != nil {
			t.Fatalf("DecodePositions step %d: %v", i, err)
		}
		for c := 0; c < 3; c++ {
			if got, want := pos[c][0], dc.AppendedPositions[c][i]; got != want {
				t.Fatalf("decode step %d channel %d=%d want %d", i, c, got, want)
			}
		}
	}
	if got := dc.PrefillLen + int(dc.Delta); got != int(dc.AppendedPositions[0][0]) {
		t.Fatalf("prefill_len+delta=%d want %d", got, dc.AppendedPositions[0][0])
	}
}

func TestMropeSyntheticCases(t *testing.T) {
	root := repoRoot(t)
	var golden mropeGolden
	readJSON(t, filepath.Join(root, "tools", "vlm_m0", "fixtures", "mrope_golden.json"), &golden)
	merge := golden.SpatialMergeSize

	type spec struct {
		pre, mid, post int
	}
	specs := map[string]spec{
		"square":       {5, 0, 3},
		"wide":         {4, 2, 4},
		"high":         {3, 0, 2},
		"extreme_wide": {3, 0, 2},
		"extreme_high": {3, 0, 2},
		"two_images":   {2, 1, 2},
		"text_only":    {7, 0, 0},
	}
	for _, tc := range golden.SyntheticCases {
		tc := tc
		t.Run(tc.Name, func(t *testing.T) {
			if !tc.EqualPositions || !tc.EqualDelta || tc.MaxDiff != 0 {
				t.Fatalf("golden synthetic case is not an equality case: %+v", tc)
			}
			var types []int
			var grids []Grid
			if tc.Name == "text_only" {
				types = make([]int, tc.SeqLen)
			} else {
				sp, ok := specs[tc.Name]
				if !ok {
					t.Fatalf("unknown synthetic case %q", tc.Name)
				}
				if len(tc.GridTHW) == 0 {
					t.Fatalf("case %s has no grid", tc.Name)
				}
				if tc.Name == "two_images" {
					g1, g2 := tc.GridTHW[0], tc.GridTHW[1]
					m1 := (g1[1] / merge) * (g1[2] / merge)
					m2 := (g2[1] / merge) * (g2[2] / merge)
					types = append(types, make([]int, sp.pre)...)
					for i := 0; i < m1; i++ {
						types = append(types, 1)
					}
					types = append(types, make([]int, sp.mid)...)
					for i := 0; i < m2; i++ {
						types = append(types, 1)
					}
					types = append(types, make([]int, sp.post)...)
					grids = []Grid{{g1[0], g1[1], g1[2]}, {g2[0], g2[1], g2[2]}}
				} else {
					g := tc.GridTHW[0]
					m := (g[1] / merge) * (g[2] / merge)
					types = append(types, make([]int, sp.pre)...)
					for i := 0; i < m; i++ {
						types = append(types, 1)
					}
					types = append(types, make([]int, sp.post)...)
					grids = []Grid{{g[0], g[1], g[2]}}
				}
			}
			if len(types) != tc.SeqLen {
				t.Fatalf("reconstructed seq len=%d want %d", len(types), tc.SeqLen)
			}
			out, err := Compute(Input{
				TokenTypeIDs:     [][]int{types},
				ImageGrids:       grids,
				SpatialMergeSize: merge,
			})
			if err != nil {
				t.Fatalf("Compute: %v", err)
			}
			wantDelta := tc.HfDelta[0][0]
			if out.PositionDeltas[0] != wantDelta {
				t.Fatalf("delta=%d want %d", out.PositionDeltas[0], wantDelta)
			}
			if tc.ExpectedPostStart != nil {
				wantStart := int64(*tc.ExpectedPostStart)
				if len(tc.PostImageTextPositions) != 3 {
					t.Fatalf("golden post positions channels=%d", len(tc.PostImageTextPositions))
				}
				firstPost := len(types) - 1
				for i := len(types) - 1; i >= 0 && types[i] == 0; i-- {
					firstPost = i
				}
				for c := 0; c < 3; c++ {
					row := tc.PostImageTextPositions[c]
					for k, val := range row {
						if val != wantStart+int64(k) {
							t.Fatalf("golden post position channel=%d k=%d=%d want %d", c, k, val, wantStart+int64(k))
						}
						got := out.PositionIDs[c][0][firstPost+k]
						if got != val {
							t.Fatalf("output post position channel=%d k=%d=%d want %d", c, k, got, val)
						}
					}
				}
			}
		})
	}
}

type m1GoldenForMRope struct {
	Cases []struct {
		ID            string      `json:"id"`
		MMTokenTypes  []int       `json:"mm_token_type_ids"`
		AttentionMask []int       `json:"attention_mask"`
		ImageGridTHW  [][3]int    `json:"image_grid_thw"`
		PositionIDs   [][][]int64 `json:"position_ids"`
		RopeDelta     int64       `json:"rope_delta"`
	} `json:"cases"`
}

func checkMropeGolden(t *testing.T, fixtureName string) {
	t.Helper()
	root := repoRoot(t)
	var golden m1GoldenForMRope
	readJSON(t, filepath.Join(root, "tools", "vlm_m1", "fixtures", fixtureName), &golden)
	if len(golden.Cases) == 0 {
		t.Fatalf("%s has no cases", fixtureName)
	}
	for _, tc := range golden.Cases {
		tc := tc
		t.Run(tc.ID, func(t *testing.T) {
			out, err := Compute(Input{
				TokenTypeIDs:     [][]int{tc.MMTokenTypes},
				ImageGrids:       gridsFromTHW(tc.ImageGridTHW),
				AttentionMask:    [][]bool{boolMask(tc.AttentionMask)},
				SpatialMergeSize: 2,
			})
			if err != nil {
				t.Fatalf("Compute: %v", err)
			}
			if !reflect.DeepEqual(out.PositionIDs, tc.PositionIDs) {
				t.Fatalf("position_ids mismatch for %s", tc.ID)
			}
			if out.PositionDeltas[0] != tc.RopeDelta {
				t.Fatalf("delta=%d want %d", out.PositionDeltas[0], tc.RopeDelta)
			}
		})
	}
}

func TestMropeMatchesM1GoldenCases(t *testing.T) {
	checkMropeGolden(t, "m1_golden.json")
}

func TestMropeMatchesManifestPromptFixture(t *testing.T) {
	checkMropeGolden(t, "m1_manifest_prompt_fixture.json")
}

func TestMropeAttentionMaskBatchAndPadding(t *testing.T) {
	// Batch 0 has no padding; batch 1 has a right-side masked position.
	out, err := Compute(Input{
		TokenTypeIDs: [][]int{
			{0, 1, 0, 0},
			{1, 1, 0, 0},
		},
		ImageGrids:       []Grid{{1, 2, 2}, {1, 4, 2}},
		AttentionMask:    [][]bool{{true, true, true, true}, {true, true, true, false}},
		SpatialMergeSize: 2,
	})
	if err != nil {
		t.Fatalf("Compute: %v", err)
	}
	wantPos := [][][]int64{
		{{0, 1, 2, 3}, {0, 0, 2, 0}},
		{{0, 1, 2, 3}, {0, 1, 2, 0}},
		{{0, 1, 2, 3}, {0, 0, 2, 0}},
	}
	if !reflect.DeepEqual(out.PositionIDs, wantPos) {
		t.Fatalf("position_ids=%v want %v", out.PositionIDs, wantPos)
	}
	if !reflect.DeepEqual(out.PositionDeltas, []int64{0, 0}) {
		t.Fatalf("deltas=%v want [0 0]", out.PositionDeltas)
	}
}

func TestMropeErrors(t *testing.T) {
	validTypes := [][]int{{0, 1, 0}}
	validGrids := []Grid{{1, 2, 2}}
	cases := []struct {
		name string
		in   Input
		want string
	}{
		{"bad_merge", Input{TokenTypeIDs: validTypes, SpatialMergeSize: 0}, "invalid spatial_merge_size"},
		{"empty_batch", Input{SpatialMergeSize: 2}, "empty batch"},
		{"empty_seq", Input{TokenTypeIDs: [][]int{{}}, SpatialMergeSize: 2}, "empty sequence"},
		{"mask_batch", Input{TokenTypeIDs: validTypes, ImageGrids: validGrids, SpatialMergeSize: 2, AttentionMask: [][]bool{{true, true, true}, {true}}}, "attention_mask batch"},
		{"mask_seq", Input{TokenTypeIDs: validTypes, ImageGrids: validGrids, SpatialMergeSize: 2, AttentionMask: [][]bool{{true, true}}}, "attention_mask[0] len"},
		{"token_type", Input{TokenTypeIDs: [][]int{{0, 2}}, SpatialMergeSize: 2}, "unsupported token type 2"},
		{"missing_grid", Input{TokenTypeIDs: validTypes, SpatialMergeSize: 2}, "no matching image_grid_thw"},
		{"bad_grid", Input{TokenTypeIDs: validTypes, ImageGrids: []Grid{{1, 0, 2}}, SpatialMergeSize: 2}, "invalid image grid"},
		{"not_divisible", Input{TokenTypeIDs: validTypes, ImageGrids: []Grid{{1, 3, 2}}, SpatialMergeSize: 2}, "not divisible"},
		{"count_mismatch", Input{TokenTypeIDs: validTypes, ImageGrids: []Grid{{1, 4, 2}}, SpatialMergeSize: 2}, "needs 2"},
		{"extra_grid", Input{TokenTypeIDs: validTypes, ImageGrids: []Grid{{1, 2, 2}, {1, 2, 2}}, SpatialMergeSize: 2}, "were not consumed"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Compute(tc.in)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v want substring %q", err, tc.want)
			}
		})
	}
	if _, err := DecodePositions(-1, nil); err == nil || !strings.Contains(err.Error(), "negative prefill_len") {
		t.Fatalf("negative prefill_len err=%v", err)
	}
	pos, err := DecodePositions(3, []int64{-1, 2})
	if err != nil {
		t.Fatalf("DecodePositions: %v", err)
	}
	want := [][]int64{{2, 5}, {2, 5}, {2, 5}}
	if !reflect.DeepEqual(pos, want) {
		t.Fatalf("decode pos=%v want %v", pos, want)
	}
}
