package main

import "testing"

func TestResolveCategory(t *testing.T) {
	coco := &cocoFile{Categories: []cocoCategory{
		{ID: 1, Name: "person"},
		{ID: 3, Name: "car"},
		{ID: 60, Name: "donut"},
	}}
	cases := []struct {
		sel      string
		wantID   int
		wantName string
		wantErr  bool
	}{
		{"person", 1, "person", false},
		{"Person", 1, "person", false},
		{"3", 3, "car", false},
		{" 60 ", 60, "donut", false},
		{"truck", 0, "", true},
		{"0", 0, "", true},
		{"-1", 0, "", true},
	}
	for _, tc := range cases {
		id, name, err := resolveCategory(coco, tc.sel)
		if tc.wantErr {
			if err == nil {
				t.Fatalf("resolveCategory(%q) err=nil want error", tc.sel)
			}
			continue
		}
		if err != nil || id != tc.wantID || name != tc.wantName {
			t.Fatalf("resolveCategory(%q)=(%d,%q,%v) want (%d,%q,nil)", tc.sel, id, name, err, tc.wantID, tc.wantName)
		}
	}
	ambiguous := &cocoFile{Categories: []cocoCategory{{ID: 1, Name: "Cat"}, {ID: 2, Name: "CAT"}}}
	if _, _, err := resolveCategory(ambiguous, "cat"); err == nil {
		t.Fatal("expected ambiguity error")
	}
}

func TestNormalizedBoxToSourcePixels(t *testing.T) {
	box, ok := normalizedBoxToSourcePixels([4]float64{0, 0.5, 1, 1}, 1280, 720)
	if !ok || box != [4]float64{0, 360, 1280, 720} {
		t.Fatalf("valid box got %v %t", box, ok)
	}
	for _, bad := range [][4]float64{
		{0, 0, 0, 1}, {0, 0, 1.1, 1}, {-0.1, 0, 1, 1}, {0, 0, 1, 1.01},
	} {
		if _, ok := normalizedBoxToSourcePixels(bad, 1280, 720); ok {
			t.Fatalf("invalid box %v accepted", bad)
		}
	}
}
