package ltdetr

import (
	"reflect"
	"testing"
)

func TestSplitLabelsByBatchIncludesFinalSlot(t *testing.T) {
	labels := []int64{1, 2, 3, 8, 8, 8}
	got := splitLabelsByBatch(labels, 2, 3)
	want := [][]int64{{1, 2, 3}, {8, 8, 8}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("splitLabelsByBatch=%v want %v", got, want)
	}
	// Verify the last slot was the historical regression case: the old strict
	// bound check len(labels) > (i+1)*stride returned nil for i=batchSize-1.
	if len(got[1]) != 3 || got[1][0] != 8 {
		t.Fatalf("final batch labels lost: %v", got[1])
	}
}

func TestSplitLabelsByBatchPartialAndMissing(t *testing.T) {
	if got := splitLabelsByBatch(nil, 2, 3); !reflect.DeepEqual(got, [][]int64{nil, nil}) {
		t.Fatalf("nil labels=%v", got)
	}
	if got := splitLabelsByBatch([]int64{4, 5}, 2, 3); !reflect.DeepEqual(got, [][]int64{{4, 5}, nil}) {
		t.Fatalf("short labels=%v", got)
	}
	if got := splitLabelsByBatch([]int64{1, 2, 3, 4}, 2, 3); !reflect.DeepEqual(got, [][]int64{{1, 2, 3}, {4}}) {
		t.Fatalf("truncated second slot=%v", got)
	}
	if got := splitLabelsByBatch([]int64{1, 2}, 2, 0); !reflect.DeepEqual(got, [][]int64{nil, nil}) {
		t.Fatalf("zero stride=%v", got)
	}
}
