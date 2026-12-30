package vlm

import (
	"fmt"
	"strings"
)

// validateCapabilitiesManifest enforces cross-field consistency of the
// manifest capability declarations. Declarations are the single source of
// truth for optional runtime features, so contradictory or ambiguous claims
// fail closed at load time instead of surfacing as silent no-ops later.
func validateCapabilitiesManifest(m *manifestFile) error {
	if m == nil {
		return fmt.Errorf("vlm: manifest is not initialized")
	}
	c := &m.VLM.Capabilities
	if c.MaskDecoder && !c.ObjectHiddenPreNorm {
		return fmt.Errorf("vlm: manifest vlm.capabilities.mask_decoder=true requires object_hidden_pre_norm=true")
	}
	if c.ObjectHiddenPreNorm && m.VLM.Text.ObjTokenID < 0 {
		return fmt.Errorf("vlm: manifest vlm.capabilities.object_hidden_pre_norm=true requires vlm.text.obj_token_id >= 0 (got %d)", m.VLM.Text.ObjTokenID)
	}
	seen := make(map[string]bool, len(c.Tasks))
	for _, task := range c.Tasks {
		if strings.TrimSpace(task) == "" {
			return fmt.Errorf("vlm: manifest vlm.capabilities.tasks contains an empty task name")
		}
		if seen[task] {
			return fmt.Errorf("vlm: manifest vlm.capabilities.tasks contains duplicate task %q", task)
		}
		seen[task] = true
	}
	for task := range c.TaskEvidence {
		if !seen[task] {
			return fmt.Errorf("vlm: manifest vlm.capabilities.task_evidence contains undeclared task %q", task)
		}
	}
	return nil
}

// validateRequestCapabilities checks request-time optional feature flags
// against the manifest capabilities before preprocessing or inference starts.
func validateRequestCapabilities(m *validatedManifest, req Request) error {
	if m == nil || m.Raw == nil {
		return fmt.Errorf("vlm: manifest is not initialized")
	}
	raw := m.Raw
	c := &raw.VLM.Capabilities
	if req.CollectMaskFeatures {
		if !m.HasMaskDecoder {
			return fmt.Errorf("%w: Request.CollectMaskFeatures requires manifest capabilities.mask_decoder=true", ErrMaskDecoderUnavailable)
		}
		if !c.ObjectHiddenPreNorm {
			return fmt.Errorf("%w: Request.CollectMaskFeatures requires manifest capabilities.object_hidden_pre_norm=true", ErrObjectHiddenUnavailable)
		}
	}
	if req.CollectObjectHidden && !c.ObjectHiddenPreNorm {
		return fmt.Errorf("%w: Request.CollectObjectHidden requires manifest capabilities.object_hidden_pre_norm=true", ErrObjectHiddenUnavailable)
	}
	if (req.CollectObjectHidden || req.CollectMaskFeatures) && raw.VLM.Text.ObjTokenID < 0 {
		return fmt.Errorf("%w: manifest text.obj_token_id %d declares no <OBJ> token", ErrObjectHiddenUnavailable, raw.VLM.Text.ObjTokenID)
	}
	return nil
}

// validatePromptModalities rejects prompt tokens whose modality is not
// declared verified by the manifest, and video tokens because this runtime
// implements image-only prefill. Token id 0 is treated as "video token not
// declared" so older manifests that omit video_token_id stay compatible.
func validatePromptModalities(m *validatedManifest, rawIDs []int) error {
	if m == nil || m.Raw == nil {
		return fmt.Errorf("vlm: manifest is not initialized")
	}
	videoID := m.Raw.VLM.Text.VideoTokenID
	if videoID <= 0 {
		return nil
	}
	for _, id := range rawIDs {
		if id != videoID {
			continue
		}
		if !m.Raw.VLM.Capabilities.Video {
			return fmt.Errorf("vlm: prompt contains video token id %d but manifest capabilities.video=false", videoID)
		}
		return fmt.Errorf("vlm: prompt contains video token id %d; video input is not supported by this runtime", videoID)
	}
	return nil
}
