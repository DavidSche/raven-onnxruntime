package vlm

import (
	"fmt"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

// Default safety-envelope values for inference on a 12 GiB consumer GPU.
// The image boundary is deliberately stricter than the model manifest's
// structural max_pixels=2073600: the measured safe boundary on an RTX 4070 Ti
// (12282 MiB) is 1216x1216 (peak ~11.86 GiB; 1280x1280 OOMs). The text
// boundary matches the manifest max_text_len=8192 and was verified with real
// 8190-prompt + 2-decode prefill/decode (peak ~10.1 GiB) using the default
// 1024-token chunked prefill. Chunked prefill is what keeps long-context
// decoder activation memory bounded; callers overriding PrefillChunkTokens to
// very large values assume the resulting memory risk themselves.
const (
	DefaultSafeMaxImagePixels  = 1216 * 1216 // 1,478,656
	DefaultSafeMaxTextLen      = 8192        // manifest max_text_len; verified 8190+2 with chunk=1024
	DefaultSafeMaxVisualTokens = 1444        // floor(1,478,656 / (16*2)^2)
)

// SafetyLimits is the resolved runtime envelope enforced before any vision,
// tokenization/prefill or decoder work. Requests exceeding it fail with a
// typed error; inputs are never silently truncated or downscaled outside the
// manifest's processor configuration.
type SafetyLimits struct {
	MaxImagePixels  int
	MaxVisualTokens int
	MaxTextLen      int
	MaxNewTokens    int
}

// MaxNewTokensLimitError is returned when a request asks for more generated
// tokens than the resolved safety envelope / manifest allows.
type MaxNewTokensLimitError struct {
	Requested int
	Limit     int
}

func (e *MaxNewTokensLimitError) Error() string {
	return fmt.Sprintf("vlm: max_new_tokens limit exceeded: requested=%d exceeds max_new_tokens=%d", e.Requested, e.Limit)
}

// ImagePixelLimitError is returned before preprocessing when the smart-resized
// image would exceed the runtime image-pixel envelope. It never silently
// resizes to a different resolution than manifest max_pixels specifies.
type ImagePixelLimitError struct {
	SourceWidth    int
	SourceHeight   int
	ResizedWidth   int
	ResizedHeight  int
	ResizedPixels  int
	MaxImagePixels int
}

func (e *ImagePixelLimitError) Error() string {
	return fmt.Sprintf(
		"vlm: image pixel limit exceeded: source=%dx%d smart_resize=%dx%d pixels=%d exceeds max_image_pixels=%d",
		e.SourceWidth, e.SourceHeight, e.ResizedWidth, e.ResizedHeight, e.ResizedPixels, e.MaxImagePixels,
	)
}

// VisualTokenLimitError is returned before preprocessing when the image would
// produce more merged visual tokens than the resolved envelope allows.
type VisualTokenLimitError struct {
	SourceWidth     int
	SourceHeight    int
	ResizedWidth    int
	ResizedHeight   int
	VisualTokens    int
	MaxVisualTokens int
}

func (e *VisualTokenLimitError) Error() string {
	return fmt.Sprintf(
		"vlm: visual token limit exceeded: source=%dx%d smart_resize=%dx%d visual_tokens=%d exceeds max_visual_tokens=%d",
		e.SourceWidth, e.SourceHeight, e.ResizedWidth, e.ResizedHeight, e.VisualTokens, e.MaxVisualTokens,
	)
}

// resolveSafetyLimits applies Config overrides on top of the manifest's
// declared safety envelope (vlm.safety) or the recommended 12 GiB defaults
// derived from the structural manifest bounds. Zero config fields select the
// manifest safety envelope when explicitly declared; otherwise they select the
// recommended defaults capped by the structural manifest (or the manifest
// value when stricter). Values above the resolved manifest envelope are
// rejected explicitly.
func resolveSafetyLimits(cfg Config, m *manifestFile) (SafetyLimits, error) {
	if m == nil {
		return SafetyLimits{}, fmt.Errorf("vlm: nil manifest for safety limits")
	}
	manifestMaxPixels := m.Params.MaxPixels
	manifestMaxText := m.Params.MaxTextLen
	manifestMaxNew := m.Params.MaxNewTokens
	if manifestMaxPixels <= 0 || manifestMaxText <= 0 || manifestMaxNew <= 0 {
		return SafetyLimits{}, fmt.Errorf("vlm: invalid manifest limits max_pixels=%d max_text_len=%d max_new_tokens=%d",
			manifestMaxPixels, manifestMaxText, manifestMaxNew)
	}
	if m.VLM.ImageProcessor.PatchSize <= 0 || m.VLM.ImageProcessor.MergeSize <= 0 {
		return SafetyLimits{}, fmt.Errorf("vlm: invalid image processor patch_size=%d merge_size=%d",
			m.VLM.ImageProcessor.PatchSize, m.VLM.ImageProcessor.MergeSize)
	}
	unit := m.VLM.ImageProcessor.PatchSize * m.VLM.ImageProcessor.MergeSize
	if unit <= 0 || unit > 1<<20 {
		return SafetyLimits{}, fmt.Errorf("vlm: invalid image pixels-per-visual-token unit %d", unit)
	}

	// Envelope upper bounds: an explicit manifest safety declaration is
	// authoritative (it is already validated against the structural manifest
	// bounds); legacy manifests fall back to the structural values.
	safetyDeclared := m.VLM.Safety != nil
	capPixels := manifestMaxPixels
	capText := manifestMaxText
	capNew := manifestMaxNew
	capVisual := manifestMaxPixels / (unit * unit)
	if capVisual < 1 {
		capVisual = 1
	}
	if safetyDeclared {
		s := m.VLM.Safety
		capPixels = s.MaxImagePixels
		capVisual = s.MaxVisualTokens
		capText = s.MaxTextLen
		capNew = s.MaxNewTokens
	}

	imgPx := cfg.MaxImagePixels
	if imgPx == 0 {
		if safetyDeclared {
			imgPx = capPixels
		} else {
			imgPx = DefaultSafeMaxImagePixels
			if manifestMaxPixels < imgPx {
				imgPx = manifestMaxPixels
			}
		}
	}
	if imgPx < 0 {
		return SafetyLimits{}, fmt.Errorf("vlm: MaxImagePixels must be >= 0, got %d", imgPx)
	}
	if imgPx > capPixels {
		if safetyDeclared {
			return SafetyLimits{}, fmt.Errorf("vlm: MaxImagePixels=%d exceeds manifest safety.max_image_pixels=%d", imgPx, capPixels)
		}
		return SafetyLimits{}, fmt.Errorf("vlm: MaxImagePixels=%d exceeds manifest max_pixels=%d", imgPx, manifestMaxPixels)
	}

	visual := cfg.MaxVisualTokens
	if visual == 0 {
		if safetyDeclared {
			visual = capVisual
		} else {
			visual = imgPx / (unit * unit)
			if visual < 1 {
				visual = 1
			}
			if visual > DefaultSafeMaxVisualTokens {
				visual = DefaultSafeMaxVisualTokens
			}
		}
	}
	if visual < 0 {
		return SafetyLimits{}, fmt.Errorf("vlm: MaxVisualTokens must be >= 0, got %d", visual)
	}
	if visual > capVisual {
		if safetyDeclared {
			return SafetyLimits{}, fmt.Errorf("vlm: MaxVisualTokens=%d exceeds manifest safety.max_visual_tokens=%d", visual, capVisual)
		}
		return SafetyLimits{}, fmt.Errorf("vlm: MaxVisualTokens=%d exceeds manifest max_visual_tokens=%d", visual, capVisual)
	}

	textLen := cfg.MaxTextLen
	if textLen == 0 {
		if safetyDeclared {
			textLen = capText
		} else {
			textLen = DefaultSafeMaxTextLen
			if manifestMaxText < textLen {
				textLen = manifestMaxText
			}
		}
	}
	if textLen < 0 {
		return SafetyLimits{}, fmt.Errorf("vlm: MaxTextLen must be >= 0, got %d", textLen)
	}
	if textLen > capText {
		if safetyDeclared {
			return SafetyLimits{}, fmt.Errorf("vlm: MaxTextLen=%d exceeds manifest safety.max_text_len=%d", textLen, capText)
		}
		return SafetyLimits{}, fmt.Errorf("vlm: MaxTextLen=%d exceeds manifest max_text_len=%d", textLen, manifestMaxText)
	}

	maxNew := cfg.MaxNewTokens
	if maxNew == 0 {
		if safetyDeclared {
			maxNew = capNew
		} else {
			maxNew = manifestMaxNew
		}
	}
	if maxNew < 0 {
		return SafetyLimits{}, fmt.Errorf("vlm: MaxNewTokens must be >= 0, got %d", maxNew)
	}
	if maxNew > capNew {
		if safetyDeclared {
			return SafetyLimits{}, fmt.Errorf("vlm: MaxNewTokens=%d exceeds manifest safety.max_new_tokens=%d", maxNew, capNew)
		}
		return SafetyLimits{}, fmt.Errorf("vlm: MaxNewTokens=%d exceeds manifest max_new_tokens=%d", maxNew, manifestMaxNew)
	}
	return SafetyLimits{
		MaxImagePixels:  imgPx,
		MaxVisualTokens: visual,
		MaxTextLen:      textLen,
		MaxNewTokens:    maxNew,
	}, nil
}

// checkImageEnvelope validates the dimensions produced by imageproc.SmartResize
// against the resolved safety envelope. It is pure and runs before any pixel
// buffer allocation or bicubic preprocessing.
func checkImageEnvelope(srcW, srcH, resizedW, resizedH int, imgCfg imageproc.Config, limits SafetyLimits) error {
	pixels64 := int64(resizedW) * int64(resizedH)
	if pixels64 > int64(limits.MaxImagePixels) {
		pixels := int(pixels64)
		if pixels64 > int64(int(^uint(0)>>1)) {
			pixels = int(^uint(0) >> 1)
		}
		return &ImagePixelLimitError{
			SourceWidth:    srcW,
			SourceHeight:   srcH,
			ResizedWidth:   resizedW,
			ResizedHeight:  resizedH,
			ResizedPixels:  pixels,
			MaxImagePixels: limits.MaxImagePixels,
		}
	}
	gridH := resizedH / imgCfg.PatchSize
	gridW := resizedW / imgCfg.PatchSize
	if gridH <= 0 || gridW <= 0 || gridH%imgCfg.MergeSize != 0 || gridW%imgCfg.MergeSize != 0 {
		return fmt.Errorf("imageproc: resized size %dx%d invalid for patch_size=%d merge_size=%d", resizedW, resizedH, imgCfg.PatchSize, imgCfg.MergeSize)
	}
	tokens64 := int64(gridH/imgCfg.MergeSize) * int64(gridW/imgCfg.MergeSize)
	if tokens64 > int64(limits.MaxVisualTokens) {
		return &VisualTokenLimitError{
			SourceWidth:     srcW,
			SourceHeight:    srcH,
			ResizedWidth:    resizedW,
			ResizedHeight:   resizedH,
			VisualTokens:    int(tokens64),
			MaxVisualTokens: limits.MaxVisualTokens,
		}
	}
	return nil
}
