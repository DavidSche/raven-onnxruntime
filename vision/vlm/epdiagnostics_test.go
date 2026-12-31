package vlm

import (
	"reflect"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/ort"
)

func TestSummariseEPAssignmentSortsAndAggregates(t *testing.T) {
	subs := []ort.EPAssignedSubgraph{
		{
			EPName: "CUDAExecutionProvider",
			Nodes: []ort.EPAssignedNode{
				{OperatorType: "MatMul"},
				{OperatorType: "MatMul"},
				{OperatorType: "Add"},
			},
		},
		{
			EPName: "CPUExecutionProvider",
			Nodes: []ort.EPAssignedNode{
				{OperatorType: "Shape"},
			},
		},
		{
			EPName: "CUDAExecutionProvider",
			Nodes: []ort.EPAssignedNode{
				{OperatorType: "Concat"},
			},
		},
	}
	got := summariseEPAssignment(subs)
	want := []ProviderNodeStats{
		{
			EPName:        "CPUExecutionProvider",
			SubgraphCount: 1,
			NodeCount:     1,
			OpCounts:      map[string]int{"Shape": 1},
		},
		{
			EPName:        "CUDAExecutionProvider",
			SubgraphCount: 2,
			NodeCount:     4,
			OpCounts:      map[string]int{"Add": 1, "Concat": 1, "MatMul": 2},
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("summariseEPAssignment = %+v, want %+v", got, want)
	}
}

func TestSummariseEPAssignmentEmpty(t *testing.T) {
	got := summariseEPAssignment(nil)
	if got == nil {
		t.Fatalf("summariseEPAssignment(nil) must return an empty slice, got nil")
	}
	if len(got) != 0 {
		t.Fatalf("summariseEPAssignment(nil) = %+v, want empty", got)
	}
}

func TestEPAssignmentStatsNilAndDestroyed(t *testing.T) {
	var nilEngine *Engine
	if got := nilEngine.EPAssignmentStats(); len(got) != 0 {
		t.Fatalf("nil engine stats = %+v, want empty", got)
	}
	destroyed := &Engine{destroyed: true}
	if got := destroyed.EPAssignmentStats(); len(got) != 0 {
		t.Fatalf("destroyed engine stats = %+v, want empty", got)
	}
}
