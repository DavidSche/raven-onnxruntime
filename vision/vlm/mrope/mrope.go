// Package mrope implements Qwen3-VL / WeVisOne-VL M-RoPE position_ids.
package mrope

import "fmt"

// Grid is one image_grid_thw entry in [T, H, W] order.
type Grid [3]int

// Input matches transformers' Qwen3VLModel.get_rope_index arguments.
type Input struct {
	// TokenTypeIDs is [batch][seq]: 0 text, 1 image (video/2 unsupported).
	TokenTypeIDs [][]int
	// ImageGrids is the flattened list of image grids consumed in order by
	// image token groups across the batch.
	ImageGrids []Grid
	// AttentionMask is optional [batch][seq] (false = padded). Nil means all
	// positions are valid.
	AttentionMask [][]bool
	// SpatialMergeSize is vision_config.spatial_merge_size (2 for WeVisOne).
	SpatialMergeSize int
}

// Output matches get_rope_index.
type Output struct {
	// PositionIDs is [3][batch][seq] (T, H, W channels), zero at masked positions.
	PositionIDs [][][]int64
	// PositionDeltas is [batch] mrope_position_deltas.
	PositionDeltas []int64
	// DeltaMatrix mirrors the HF return shape [batch][1].
	DeltaMatrix [][]int64
}

// Compute reproduces Qwen3VLModel.get_rope_index for text+image inputs.
func Compute(in Input) (*Output, error) {
	if in.SpatialMergeSize <= 0 {
		return nil, fmt.Errorf("mrope: invalid spatial_merge_size %d", in.SpatialMergeSize)
	}
	batch := len(in.TokenTypeIDs)
	if batch == 0 {
		return nil, fmt.Errorf("mrope: empty batch")
	}
	seq := len(in.TokenTypeIDs[0])
	if seq == 0 {
		return nil, fmt.Errorf("mrope: empty sequence")
	}
	if in.AttentionMask != nil {
		if len(in.AttentionMask) != batch {
			return nil, fmt.Errorf("mrope: attention_mask batch=%d != token_type_ids batch=%d", len(in.AttentionMask), batch)
		}
		for b := range in.TokenTypeIDs {
			if len(in.AttentionMask[b]) != len(in.TokenTypeIDs[b]) {
				return nil, fmt.Errorf("mrope: attention_mask[%d] len=%d != seq len=%d", b, len(in.AttentionMask[b]), len(in.TokenTypeIDs[b]))
			}
		}
	}
	pos := make([][][]int64, 3)
	for i := 0; i < 3; i++ {
		pos[i] = make([][]int64, batch)
		for b := 0; b < batch; b++ {
			pos[i][b] = make([]int64, seq)
		}
	}
	deltas := make([]int64, batch)
	gridIdx := 0
	merge := in.SpatialMergeSize

	for b := 0; b < batch; b++ {
		types := in.TokenTypeIDs[b]
		if len(types) != seq {
			return nil, fmt.Errorf("mrope: token_type_ids[%d] len=%d != seq len=%d", b, len(types), seq)
		}
		validPos := make([]int, 0, seq)
		validTypes := make([]int, 0, seq)
		for i, t := range types {
			if t != 0 && t != 1 {
				return nil, fmt.Errorf("mrope: unsupported token type %d at batch=%d pos=%d (only text=0,image=1)", t, b, i)
			}
			if in.AttentionMask != nil && !in.AttentionMask[b][i] {
				continue
			}
			validPos = append(validPos, i)
			validTypes = append(validTypes, t)
		}
		// Group consecutive valid token types.
		var maxPos int64
		hasPos := false
		record := func(channel int, slot int, v int64) {
			pos[channel][b][validPos[slot]] = v
			if !hasPos || v > maxPos {
				maxPos = v
				hasPos = true
			}
		}
		currentPos := 0
		n := len(validTypes)
		i := 0
		for i < n {
			modality := validTypes[i]
			j := i + 1
			for j < n && validTypes[j] == modality {
				j++
			}
			start := i
			end := j
			if modality == 0 {
				textLen := end - start
				for k := 0; k < textLen; k++ {
					v := int64(currentPos + k)
					record(0, start+k, v)
					record(1, start+k, v)
					record(2, start+k, v)
				}
				currentPos += textLen
			} else {
				if gridIdx >= len(in.ImageGrids) {
					return nil, fmt.Errorf("mrope: image token group batch=%d positions [%d,%d) has no matching image_grid_thw entry", b, start, end)
				}
				grid := in.ImageGrids[gridIdx]
				gridIdx++
				if grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0 {
					return nil, fmt.Errorf("mrope: invalid image grid [%d,%d,%d]", grid[0], grid[1], grid[2])
				}
				if grid[1]%merge != 0 || grid[2]%merge != 0 {
					return nil, fmt.Errorf("mrope: image grid [%d,%d,%d] not divisible by spatial_merge_size=%d", grid[0], grid[1], grid[2], merge)
				}
				llmT := grid[0]
				llmH := grid[1] / merge
				llmW := grid[2] / merge
				wantLen := llmT * llmH * llmW
				gotLen := end - start
				if gotLen != wantLen {
					return nil, fmt.Errorf("mrope: image token group batch=%d has %d tokens but grid [%d,%d,%d] (merge=%d) needs %d", b, gotLen, grid[0], grid[1], grid[2], merge, wantLen)
				}
				slot := start
				for t := 0; t < llmT; t++ {
					for h := 0; h < llmH; h++ {
						for w := 0; w < llmW; w++ {
							record(0, slot, int64(currentPos+t))
							record(1, slot, int64(currentPos+h))
							record(2, slot, int64(currentPos+w))
							slot++
						}
					}
				}
				// HF: current_pos += max(grid_h, grid_w) // spatial_merge_size
				m := grid[1]
				if grid[2] > m {
					m = grid[2]
				}
				currentPos += m / merge
			}
			i = j
		}
		if hasPos {
			deltas[b] = maxPos + 1 - int64(len(validPos))
		} else {
			deltas[b] = 0
		}
	}
	if gridIdx != len(in.ImageGrids) {
		return nil, fmt.Errorf("mrope: %d image_grid_thw entries were not consumed (used %d of %d)", len(in.ImageGrids)-gridIdx, gridIdx, len(in.ImageGrids))
	}
	deltaMatrix := make([][]int64, batch)
	for b := range deltas {
		deltaMatrix[b] = []int64{deltas[b]}
	}
	return &Output{PositionIDs: pos, PositionDeltas: deltas, DeltaMatrix: deltaMatrix}, nil
}

// DecodePositions returns the [3][batch] position ids for a single decode step
// after a prefill with the given deltas and prefill length.
func DecodePositions(prefillLen int, deltas []int64) ([][]int64, error) {
	if prefillLen < 0 {
		return nil, fmt.Errorf("mrope: negative prefill_len %d", prefillLen)
	}
	out := make([][]int64, 3)
	for c := 0; c < 3; c++ {
		out[c] = make([]int64, len(deltas))
	}
	for b, d := range deltas {
		v := int64(prefillLen) + d
		for c := 0; c < 3; c++ {
			out[c][b] = v
		}
	}
	return out, nil
}
