package wevisone

// Whole-image box guard constants. The model sometimes emits a near-full-frame
// box (for example <0><1><1000><1000>) for an empty target, most visibly under
// exploratory counting prompts. This guard is opt-in so default parsing stays
// line-for-line compatible with the official wevisone_vl engine.
const (
	WholeImageBoxMinCoverage = 0.95
	WholeImageBoxEdgeMargin  = 0.02
)

// IsWholeImageBox reports whether a normalized xyxy box covers nearly the
// whole image: every edge is within WholeImageBoxEdgeMargin of the frame and
// the box area is at least WholeImageBoxMinCoverage.
func IsWholeImageBox(box [4]float64) bool {
	x1, y1, x2, y2 := box[0], box[1], box[2], box[3]
	if x1 < 0 || y1 < 0 || x2 > 1 || y2 > 1 || x2 <= x1 || y2 <= y1 {
		return false
	}
	if x1 > WholeImageBoxEdgeMargin || y1 > WholeImageBoxEdgeMargin ||
		x2 < 1-WholeImageBoxEdgeMargin || y2 < 1-WholeImageBoxEdgeMargin {
		return false
	}
	return (x2-x1)*(y2-y1) >= WholeImageBoxMinCoverage
}

// FilterWholeImageBoxes returns a copy of items with whole-image boxes removed.
// Point items and labels are preserved. The input slice is not modified.
func FilterWholeImageBoxes(items []TaskItem) []TaskItem {
	if len(items) == 0 {
		return items
	}
	out := make([]TaskItem, 0, len(items))
	for _, it := range items {
		if IsWholeImageBox(it.Box) {
			continue
		}
		out = append(out, it)
	}
	return out
}

func postprocessTaskItems(items []TaskItem, req TaskRequest) []TaskItem {
	if req.RejectWholeImageBoxes {
		return FilterWholeImageBoxes(items)
	}
	return items
}
