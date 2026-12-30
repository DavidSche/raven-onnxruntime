package vlm

import (
	"fmt"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/tokenizer"
)

// DefaultPrefillChunkTokens is the maximum prompt length fed to one decoder
// prefill invocation when Config.PrefillChunkTokens is zero. Prompts at or
// below this length keep the historical single-run prefill path exactly.
const DefaultPrefillChunkTokens = 1024

// prefillChunkSize returns the configured chunk limit or the default.
func (e *Engine) prefillChunkSize() int {
	if e != nil && e.cfg.PrefillChunkTokens > 0 {
		return e.cfg.PrefillChunkTokens
	}
	return DefaultPrefillChunkTokens
}

type prefillChunkRange struct {
	start int
	end   int
}

// prefillChunkRanges partitions [0, seqLen) into contiguous non-empty chunks
// of at most chunkTokens. A non-positive or oversized chunk size yields one
// chunk covering the whole sequence.
func prefillChunkRanges(seqLen, chunkTokens int) []prefillChunkRange {
	if seqLen <= 0 {
		return nil
	}
	if chunkTokens <= 0 || seqLen <= chunkTokens {
		return []prefillChunkRange{{start: 0, end: seqLen}}
	}
	chunks := make([]prefillChunkRange, 0, (seqLen+chunkTokens-1)/chunkTokens)
	for start := 0; start < seqLen; start += chunkTokens {
		end := start + chunkTokens
		if end > seqLen {
			end = seqLen
		}
		chunks = append(chunks, prefillChunkRange{start: start, end: end})
	}
	return chunks
}

// sliceMRopeForChunk extracts the three M-RoPE channel rows for [start, end)
// from the channel-major prefill layout produced by Generate ([3*seqLen]int64:
// channel 0 positions, then channel 1, then channel 2). The result is laid out
// as [3*n]int64 matching the decoder's [3,1,n] position_ids input.
func sliceMRopeForChunk(posFlat []int64, seqLen, start, end int) ([]int64, error) {
	if seqLen <= 0 || start < 0 || end <= start || end > seqLen {
		return nil, fmt.Errorf("prefill: invalid mrope chunk range [%d,%d) for seqLen=%d", start, end, seqLen)
	}
	if len(posFlat) != 3*seqLen {
		return nil, fmt.Errorf("prefill: mrope flat length %d != 3*seqLen=%d", len(posFlat), 3*seqLen)
	}
	n := end - start
	out := make([]int64, 3*n)
	for c := 0; c < 3; c++ {
		copy(out[c*n:(c+1)*n], posFlat[c*seqLen+start:c*seqLen+end])
	}
	return out, nil
}

// chunkImageFeatures validates that the image-token placeholders in chunkIDs
// match the overlap between [chunkStart, chunkEnd) and the single expanded
// image span, and returns the matching contiguous slice of image features.
// This permits a chunk boundary to split an image span without shifting rows.
func chunkImageFeatures(
	chunkIDs []int64,
	imageTokenID int,
	hasImage bool,
	span tokenizer.ImageSpan,
	featureRows int,
	imageFeatures []float32,
	hiddenSize int,
	chunkStart, chunkEnd int,
) (int, []float32, error) {
	if hiddenSize <= 0 {
		return 0, nil, fmt.Errorf("prefill: invalid hidden size %d", hiddenSize)
	}
	placeholders := 0
	for _, id := range chunkIDs {
		if int(id) == imageTokenID {
			placeholders++
		}
	}
	if !hasImage {
		if placeholders != 0 {
			return 0, nil, fmt.Errorf("prefill: chunk has %d image placeholders but request has no image", placeholders)
		}
		return 0, nil, nil
	}
	if span.Start < 0 || span.End <= span.Start || span.End-span.Start != featureRows {
		return 0, nil, fmt.Errorf("prefill: invalid image span %+v (featureRows=%d)", span, featureRows)
	}
	if len(imageFeatures) != featureRows*hiddenSize {
		return 0, nil, fmt.Errorf("prefill: image_features length %d != featureRows=%d * hidden=%d", len(imageFeatures), featureRows, hiddenSize)
	}
	ovStart := chunkStart
	if ovStart < span.Start {
		ovStart = span.Start
	}
	ovEnd := chunkEnd
	if ovEnd > span.End {
		ovEnd = span.End
	}
	n := 0
	if ovEnd > ovStart {
		n = ovEnd - ovStart
	}
	if placeholders != n {
		return 0, nil, fmt.Errorf("prefill: chunk [%d,%d) has %d image placeholders but image span overlap is %d", chunkStart, chunkEnd, placeholders, n)
	}
	if n == 0 {
		return 0, nil, nil
	}
	from := (ovStart - span.Start) * hiddenSize
	to := (ovEnd - span.Start) * hiddenSize
	return n, imageFeatures[from:to], nil
}

// chunkDeepstack builds the zero-filled decoder deepstack inputs for one chunk
// and copies the overlap with the image span from the full vision deepstack
// outputs. Text-only chunks receive all zeros as required by the graph.
func chunkDeepstack(
	visionDS [3][]float32,
	hasImage bool,
	span tokenizer.ImageSpan,
	featureRows int,
	hiddenSize int,
	chunkStart, chunkEnd int,
) ([3][]float32, error) {
	n := chunkEnd - chunkStart
	if n <= 0 {
		return [3][]float32{}, fmt.Errorf("prefill: invalid deepstack chunk [%d,%d)", chunkStart, chunkEnd)
	}
	if hiddenSize <= 0 {
		return [3][]float32{}, fmt.Errorf("prefill: invalid hidden size %d", hiddenSize)
	}
	out := [3][]float32{
		make([]float32, n*hiddenSize),
		make([]float32, n*hiddenSize),
		make([]float32, n*hiddenSize),
	}
	if !hasImage {
		return out, nil
	}
	if span.Start < 0 || span.End <= span.Start || span.End-span.Start != featureRows {
		return [3][]float32{}, fmt.Errorf("prefill: invalid image span %+v for deepstack (featureRows=%d)", span, featureRows)
	}
	for k := 0; k < 3; k++ {
		if len(visionDS[k]) != featureRows*hiddenSize {
			return [3][]float32{}, fmt.Errorf("prefill: deepstack_%d length %d != featureRows=%d * hidden=%d", k, len(visionDS[k]), featureRows, hiddenSize)
		}
	}
	ovStart := chunkStart
	if ovStart < span.Start {
		ovStart = span.Start
	}
	ovEnd := chunkEnd
	if ovEnd > span.End {
		ovEnd = span.End
	}
	if ovEnd <= ovStart {
		return out, nil
	}
	srcRow := ovStart - span.Start
	dstRow := ovStart - chunkStart
	rows := ovEnd - ovStart
	for k := 0; k < 3; k++ {
		src := visionDS[k][srcRow*hiddenSize : (srcRow+rows)*hiddenSize]
		dst := out[k][dstRow*hiddenSize : (dstRow+rows)*hiddenSize]
		copy(dst, src)
	}
	return out, nil
}
