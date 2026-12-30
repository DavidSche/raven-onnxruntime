// Package gdinotext centralizes the tokenizer-bundle setup shared by the
// GroundingDINO and Grounded-SAM-2 text encoder paths.
package gdinotext

import (
	ort "github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/ort/ortlog"
	"github.com/DavidSche/raven-onnxruntime/vision/tokenizer"
)

// PrepareInputs tokenizes captions through the explicit cache-or-placeholder
// policy and returns the text-encoder input map plus a cleanup function that
// must be called once the text encoder Run has completed. Errors from
// tokenization are returned unwrapped so each caller can preserve its
// historical error prefix.
//
// Callers remain responsible for wrapping the returned error and for running
// the session, because the two engines use different error prefixes and
// logging components.
func PrepareInputs(session *ort.Session, captions []string, maxTextLen int, component, modelPath string) (map[string]*ort.Value, func(), error) {
	bundle, err := tokenizer.AcquireOrPlaceholder(session, captions, maxTextLen)
	if err != nil {
		return nil, nil, err
	}
	if bundle.Source == tokenizer.SourcePlaceholder {
		ortlog.Warnw(component+" using placeholder tokenizer fallback",
			"modelPath", modelPath,
			"maxTextLen", maxTextLen)
	}
	inputs := bundle.TextEncoderInputs()
	return inputs, bundle.Destroy, nil
}
