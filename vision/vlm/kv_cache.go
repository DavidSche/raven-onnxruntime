package vlm

import (
	"fmt"
	"unsafe"

	"github.com/DavidSche/raven-onnxruntime/ort"
)

// kvInitialDecodeReserve bounds the number of decode positions pre-reserved at
// request start. Small requests (including the 2-token KV scaling benchmark)
// reserve their full planned length so the first decode step never has to grow;
// long-output requests grow on demand instead of eagerly reserving a multi-GB
// KV buffer for a response that may stop early.
const kvInitialDecodeReserve = 512

// kvCapacityFor returns an exact usable capacity >= needed (minimum 1). We
// intentionally do not round to a power of two: rounding a 4096-token prompt
// plus one decode token to 8192 doubled both the KV footprint and the work per
// decode step at exactly the measured context boundaries.
func kvCapacityFor(needed int) int {
	if needed < 1 {
		return 1
	}
	return needed
}

// decoderInitialCapacity plans the initial KV capacity for one Generate call.
// The decoder runs once for prefill and at most maxNewTokens-1 additional
// steps, so reserving the full planned length (bounded by
// kvInitialDecodeReserve) avoids mid-request growth for normal responses while
// keeping early-stop requests from over-reserving.
func decoderInitialCapacity(promptTokens, maxNewTokens int) int {
	if promptTokens < 1 {
		promptTokens = 1
	}
	if maxNewTokens < 1 {
		maxNewTokens = 1
	}
	reserve := maxNewTokens - 1
	if reserve > kvInitialDecodeReserve {
		reserve = kvInitialDecodeReserve
	}
	return kvCapacityFor(promptTokens + reserve)
}

// nextKVCapacity returns the next capacity when growing from current so that it
// is at least need. Growth stays multiplicative (2x) to amortize repeated
// reallocations, but never rounds up beyond the requirement when the doubled
// value would be larger than needed only due to a small capacity.
func nextKVCapacity(current, need int) int {
	if need <= current {
		return current
	}
	if current < 1 {
		return kvCapacityFor(need)
	}
	next := current * 2
	if next < need {
		next = need
	}
	return next
}

// decoderKVCache owns preallocated capacity-sized KV buffers plus reusable
// logits/hidden outputs. It is owned by one Generate call (or one CUDA probe)
// and must be destroyed before the session/IoBinding that used it.
//
// buffered slots:
//   - active: KV buffers currently holding logicalLen valid positions (past inputs)
//   - output: next KV destination buffers (when bound); after a successful step
//     the roles swap so no KV tensor is reallocated per token.
//
// In the non-binding fallback path, session.Run allocates present outputs and
// the cache adopts them as its active set after each successful step.
type decoderKVCache struct {
	e          *Engine
	dtype      ort.TensorElementDataType
	capacity   int
	logicalLen int
	active     int
	buffers    [2]map[string]*ort.Value
	// dynamic selects contract v4: past KV inputs are exact-length and each
	// step's present KV output is adopted as the next past. pastKV holds the
	// single active set; capacity/buffers are unused in this mode.
	dynamic   bool
	pastKV    map[string]*ort.Value
	bound     bool
	logitsOut *ort.Value
	hiddenOut *ort.Value
}

func (e *Engine) newDecoderKVCache(initialCapacity int) (*decoderKVCache, error) {
	if e == nil || e.manifest == nil || e.manifest.Raw == nil || e.sessions == nil || e.sessions.decoderSess == nil {
		return nil, fmt.Errorf("decoder KV cache: engine is not initialized")
	}
	if initialCapacity < 1 {
		initialCapacity = 1
	}
	capacity := kvCapacityFor(initialCapacity)
	c := &decoderKVCache{
		e:        e,
		dtype:    e.activationElementType(),
		capacity: capacity,
		bound:    e.sessions.decoderBinding != nil,
	}
	if e.usesDynamicKV() {
		c.dynamic = true
		c.capacity = 0
		if c.bound {
			if err := c.allocHostOutputs(); err != nil {
				c.destroy()
				return nil, err
			}
		}
		return c, nil
	}
	active, err := c.allocKVSet(capacity)
	if err != nil {
		return nil, err
	}
	c.buffers[0] = active
	if c.bound {
		inactive, err := c.allocKVSet(capacity)
		if err != nil {
			destroyValueMap(c.buffers[0])
			c.buffers[0] = nil
			return nil, err
		}
		c.buffers[1] = inactive
		if err := c.allocHostOutputs(); err != nil {
			c.destroy()
			return nil, err
		}
	}
	return c, nil
}

// allocHostOutputs allocates the reusable host-readable logits and hidden
// output buffers used by the binding path.
func (c *decoderKVCache) allocHostOutputs() error {
	text := c.e.manifest.Raw.VLM.Text
	logits, err := c.e.ortEng.NewEmptyTensor([]int64{1, int64(text.VocabSize)}, c.dtype)
	if err != nil {
		return fmt.Errorf("decoder KV cache: allocate logits output: %w", err)
	}
	c.logitsOut = logits
	hidden, err := c.e.ortEng.NewEmptyTensor([]int64{1, 1, int64(text.HiddenSize)}, c.dtype)
	if err != nil {
		return fmt.Errorf("decoder KV cache: allocate hidden output: %w", err)
	}
	c.hiddenOut = hidden
	return nil
}

func (c *decoderKVCache) kvShape(capacity int) []int64 {
	text := c.e.manifest.Raw.VLM.Text
	return []int64{1, int64(text.NumKeyValueHeads), int64(capacity), int64(text.HeadDim)}
}

func (c *decoderKVCache) allocKVSet(capacity int) (map[string]*ort.Value, error) {
	text := c.e.manifest.Raw.VLM.Text
	shape := c.kvShape(capacity)
	values := make(map[string]*ort.Value, 2*text.NumLayers)
	fail := func(err error) (map[string]*ort.Value, error) {
		destroyValueMap(values)
		return nil, err
	}
	for i := 0; i < text.NumLayers; i++ {
		for _, kind := range []string{"key", "value"} {
			name := fmt.Sprintf("present_key_values.%d.%s", i, kind)
			var (
				v   *ort.Value
				err error
			)
			var mi *ort.MemoryInfo
			if c.bound {
				mi = c.e.sessions.decoderOutputMemory[name]
				if mi == nil {
					return fail(fmt.Errorf("decoder KV cache: missing output memory info for %q", name))
				}
			}
			if mi != nil {
				dt, dtErr := mi.DeviceType()
				if dtErr != nil {
					return fail(fmt.Errorf("decoder KV cache: device type for %q: %w", name, dtErr))
				}
				if dt == ort.MemoryInfoDeviceTypeCPU {
					v, err = c.e.ortEng.NewEmptyTensor(shape, c.dtype)
				} else {
					v, err = c.e.ortEng.NewEmptyTensorWithMemoryInfo(shape, c.dtype, mi)
				}
			} else {
				v, err = c.e.ortEng.NewEmptyTensor(shape, c.dtype)
			}
			if err != nil {
				return fail(fmt.Errorf("decoder KV cache: allocate %s (capacity=%d): %w", name, capacity, err))
			}
			values[name] = v
		}
	}
	if err := c.zeroKVSet(values, capacity); err != nil {
		return fail(err)
	}
	return values, nil
}

// zeroKVSet initializes every tensor in a newly allocated set to zero. KV
// buffers beyond logical_len are read (and masked) by attention; uninitialized
// memory could contain NaN/Inf, and 0 * NaN would poison otherwise masked
// positions. Host tensors are memset through their data pointer and device
// tensors receive one batched CopyTensors from a single zero host tensor.
func (c *decoderKVCache) zeroKVSet(values map[string]*ort.Value, capacity int) error {
	itemSize, err := ort.TensorElementTypeByteSize(c.dtype)
	if err != nil {
		return fmt.Errorf("decoder KV cache: zero-initialize capacity=%d: %w", capacity, err)
	}
	text := c.e.manifest.Raw.VLM.Text
	nbytes := int(uintptr(text.NumKeyValueHeads) * uintptr(capacity) * uintptr(text.HeadDim) * itemSize)
	var deviceVals []*ort.Value
	for name, v := range values {
		mi, err := v.MemoryInfo()
		if err != nil {
			return fmt.Errorf("decoder KV cache: zero-initialize %s memory info: %w", name, err)
		}
		dt, err := mi.DeviceType()
		if err != nil {
			return fmt.Errorf("decoder KV cache: zero-initialize %s device type: %w", name, err)
		}
		if dt == ort.MemoryInfoDeviceTypeCPU {
			ptr, err := v.DataPointer()
			if err != nil {
				return fmt.Errorf("decoder KV cache: zero-initialize %s data: %w", name, err)
			}
			if nbytes > 0 {
				clear(unsafe.Slice((*byte)(ptr), nbytes))
			}
		} else {
			deviceVals = append(deviceVals, v)
		}
	}
	if len(deviceVals) == 0 {
		return nil
	}
	zeroHost, err := c.e.ortEng.NewEmptyTensor(c.kvShape(capacity), c.dtype)
	if err != nil {
		return fmt.Errorf("decoder KV cache: allocate zero host tensor: %w", err)
	}
	defer zeroHost.Destroy()
	ptr, err := zeroHost.DataPointer()
	if err != nil {
		return fmt.Errorf("decoder KV cache: zero host data: %w", err)
	}
	if nbytes > 0 {
		clear(unsafe.Slice((*byte)(ptr), nbytes))
	}
	src := make([]*ort.Value, len(deviceVals))
	for i := range src {
		src[i] = zeroHost
	}
	if err := c.e.ortEng.CopyTensors(src, deviceVals); err != nil {
		return fmt.Errorf("decoder KV cache: zero-initialize %d device tensors: %w", len(deviceVals), err)
	}
	return nil
}

func (c *decoderKVCache) destroy() {
	if c == nil {
		return
	}
	destroyValueMap(c.buffers[0])
	destroyValueMap(c.buffers[1])
	c.buffers[0] = nil
	c.buffers[1] = nil
	destroyValueMap(c.pastKV)
	c.pastKV = nil
	if c.logitsOut != nil {
		c.logitsOut.Destroy()
		c.logitsOut = nil
	}
	if c.hiddenOut != nil {
		c.hiddenOut.Destroy()
		c.hiddenOut = nil
	}
}

func (c *decoderKVCache) activeKV() map[string]*ort.Value {
	return c.buffers[c.active]
}

func (c *decoderKVCache) outputKV() map[string]*ort.Value {
	return c.buffers[1-c.active]
}

// ensureCapacity grows the KV cache so it can hold at least need logical
// positions, preserving the first logicalLen positions of every layer/head.
func (c *decoderKVCache) ensureCapacity(need int) error {
	if c.dynamic {
		return fmt.Errorf("decoder KV cache: ensureCapacity called in dynamic mode")
	}
	if need <= c.capacity {
		return nil
	}
	newCap := nextKVCapacity(c.capacity, need)
	// The inactive output set is not needed to preserve the valid prefix.
	// Release it before allocating so growth never holds old active + new
	// active + new inactive (or both old sets) simultaneously. With IoBinding
	// the peak is two capacity sets instead of four.
	oldActiveIdx := c.active
	oldActive := c.buffers[oldActiveIdx]
	oldInactiveIdx := 1 - oldActiveIdx
	if c.buffers[oldInactiveIdx] != nil {
		destroyValueMap(c.buffers[oldInactiveIdx])
		c.buffers[oldInactiveIdx] = nil
	}
	newActive, err := c.allocKVSet(newCap)
	if err != nil {
		return err
	}
	if c.logicalLen > 0 {
		if err := copyKVCachePrefix(c.e, oldActive, newActive, c.logicalLen, c.capacity, newCap, c.dtype); err != nil {
			destroyValueMap(newActive)
			return err
		}
	}
	// The old active set is no longer referenced after the prefix copy.
	// Release it before allocating the new inactive set so we go from
	// oldActive+newActive to newActive+newInactive (never three sets).
	destroyValueMap(oldActive)
	c.buffers[oldActiveIdx] = nil
	var newInactive map[string]*ort.Value
	if c.bound {
		newInactive, err = c.allocKVSet(newCap)
		if err != nil {
			destroyValueMap(newActive)
			return err
		}
	}
	c.buffers[0] = newActive
	c.buffers[1] = newInactive
	c.active = 0
	c.capacity = newCap
	return nil
}

func copyKVCachePrefix(e *Engine, src, dst map[string]*ort.Value, logicalLen, oldCap, newCap int, dtype ort.TensorElementDataType) error {
	text := e.manifest.Raw.VLM.Text
	heads := text.NumKeyValueHeads
	headDim := text.HeadDim
	itemSize, err := ort.TensorElementTypeByteSize(dtype)
	if err != nil {
		return err
	}
	if logicalLen <= 0 || heads <= 0 || headDim <= 0 {
		return nil
	}
	for i := 0; i < text.NumLayers; i++ {
		for _, kind := range []string{"key", "value"} {
			name := fmt.Sprintf("present_key_values.%d.%s", i, kind)
			sv, ok := src[name]
			if !ok || sv == nil {
				return fmt.Errorf("decoder KV cache growth: missing source %q", name)
			}
			dv, ok := dst[name]
			if !ok || dv == nil {
				return fmt.Errorf("decoder KV cache growth: missing destination %q", name)
			}
			smi, err := sv.MemoryInfo()
			if err != nil {
				return fmt.Errorf("decoder KV cache growth: %s source memory info: %w", name, err)
			}
			dmi, err := dv.MemoryInfo()
			if err != nil {
				return fmt.Errorf("decoder KV cache growth: %s destination memory info: %w", name, err)
			}
			sdt, sErr := smi.DeviceType()
			ddt, dErr := dmi.DeviceType()
			if sErr != nil || dErr != nil {
				return fmt.Errorf("decoder KV cache growth: %s memory device type", name)
			}
			sptr, err := sv.DataPointer()
			if err != nil {
				return fmt.Errorf("decoder KV cache growth: %s source data: %w", name, err)
			}
			dptr, err := dv.DataPointer()
			if err != nil {
				return fmt.Errorf("decoder KV cache growth: %s destination data: %w", name, err)
			}
			if sptr == nil || dptr == nil {
				return fmt.Errorf("decoder KV cache growth: %s nil data pointer", name)
			}
			copyLen := logicalLen * headDim
			if sdt == ort.MemoryInfoDeviceTypeCPU && ddt == ort.MemoryInfoDeviceTypeCPU {
				totalBytes := int(uintptr(heads) * uintptr(oldCap) * uintptr(headDim) * itemSize)
				srcBytes := unsafe.Slice((*byte)(sptr), totalBytes)
				dstBytes := unsafe.Slice((*byte)(dptr), int(uintptr(heads)*uintptr(newCap)*uintptr(headDim)*itemSize))
				rowBytes := int(uintptr(copyLen) * itemSize)
				for h := 0; h < heads; h++ {
					srcOff := h * oldCap * headDim * int(itemSize)
					dstOff := h * newCap * headDim * int(itemSize)
					copy(dstBytes[dstOff:dstOff+rowBytes], srcBytes[srcOff:srcOff+rowBytes])
				}
				continue
			}
			// Device (or cross-device) growth: contiguous per-head views plus a
			// single batched CopyTensors call.
			viewsPerHead := heads * 2
			srcViews := make([]*ort.Value, 0, viewsPerHead)
			dstViews := make([]*ort.Value, 0, viewsPerHead)
			destroyViews := func() {
				for _, v := range srcViews {
					if v != nil {
						v.Destroy()
					}
				}
				for _, v := range dstViews {
					if v != nil {
						v.Destroy()
					}
				}
			}
			viewShape := []int64{1, 1, int64(logicalLen), int64(headDim)}
			viewBytes := uintptr(copyLen) * itemSize
			for h := 0; h < heads; h++ {
				sOff := uintptr(h*oldCap*headDim) * itemSize
				dOff := uintptr(h*newCap*headDim) * itemSize
				svView, vErr := e.ortEng.NewTensorView(smi, viewShape, dtype, unsafe.Add(sptr, sOff), viewBytes)
				if vErr != nil {
					destroyViews()
					return fmt.Errorf("decoder KV cache growth: %s source view: %w", name, vErr)
				}
				srcViews = append(srcViews, svView)
				dvView, vErr := e.ortEng.NewTensorView(dmi, viewShape, dtype, unsafe.Add(dptr, dOff), viewBytes)
				if vErr != nil {
					destroyViews()
					return fmt.Errorf("decoder KV cache growth: %s destination view: %w", name, vErr)
				}
				dstViews = append(dstViews, dvView)
			}
			copyErr := e.ortEng.CopyTensors(srcViews, dstViews)
			destroyViews()
			if copyErr != nil {
				return fmt.Errorf("decoder KV cache growth: %s copy: %w", name, copyErr)
			}
		}
	}
	return nil
}
