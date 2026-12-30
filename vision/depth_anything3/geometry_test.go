package depth_anything3

import (
	"errors"
	"strings"
	"testing"
)

func TestUpperBoundResize(t *testing.T) {
	tests := []struct {
		name         string
		origW, origH int
		inputH       int
		wantW, wantH int
	}{
		{"example_test_png", 800, 534, 518, 518, 336},
		{"example_person", 1280, 720, 518, 518, 280},
		{"square_default", 518, 518, 518, 518, 518},
		{"small_square", 10, 10, 518, 518, 518},
		{"single_pixel", 1, 1, 518, 518, 518},
		{"wide_short_edge_clamps_to_patch", 100, 1, 518, 518, 14},
		{"tall_short_edge_clamps_to_patch", 1, 100, 518, 14, 518},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotW, gotH := upperBoundResize(tc.origW, tc.origH, tc.inputH)
			if gotW != tc.wantW || gotH != tc.wantH {
				t.Fatalf("upperBoundResize(%d,%d,%d)=%dx%d want %dx%d", tc.origW, tc.origH, tc.inputH, gotW, gotH, tc.wantW, tc.wantH)
			}
			if gotW%PatchSize != 0 || gotH%PatchSize != 0 {
				t.Fatalf("upperBoundResize(%d,%d,%d)=%dx%d not multiple of patch %d", tc.origW, tc.origH, tc.inputH, gotW, gotH, PatchSize)
			}
		})
	}
}

func TestImageParamsAliasFields(t *testing.T) {
	params := imageParams{OrigW: 800, OrigH: 534, NewW: 518, NewH: 336}
	if params.OrigW != 800 || params.OrigH != 534 || params.NewW != 518 || params.NewH != 336 {
		t.Fatalf("unexpected alias fields: %+v", params)
	}
}

func TestValidateStaticInputShape(t *testing.T) {
	tests := []struct {
		name             string
		staticW, staticH int
		newW, newH       int
		origW, origH     int
		wantErr          bool
		wantSubstrings   []string
	}{
		{"static_square_matches", 518, 518, 518, 518, 518, 518, false, nil},
		{"dynamic_dims_allow_any", 0, 0, 518, 336, 800, 534, false, nil},
		{"static_square_mismatch_test_png", 518, 518, 518, 336, 800, 534, true, []string{"518x518", "800x534", "518x336", "518x518"}},
		{"static_square_mismatch_person", 518, 518, 518, 280, 1280, 720, true, []string{"1280x720", "518x280"}},
		{"single_static_width_matches", 518, 0, 518, 336, 800, 534, false, nil},
		{"single_static_height_mismatch", 0, 518, 518, 336, 800, 534, true, []string{"dynamicx518", "518x336"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateStaticInputShape(tc.staticW, tc.staticH, tc.newW, tc.newH, tc.origW, tc.origH)
			if tc.wantErr && err == nil {
				t.Fatal("expected error")
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !tc.wantErr {
				return
			}
			if !errors.Is(err, ErrStaticInputMismatch) {
				t.Fatalf("error %v does not wrap ErrStaticInputMismatch", err)
			}
			for _, sub := range tc.wantSubstrings {
				if !strings.Contains(err.Error(), sub) {
					t.Fatalf("error %q missing %q", err.Error(), sub)
				}
			}
		})
	}
}
