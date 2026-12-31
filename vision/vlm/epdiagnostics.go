package vlm

import (
	"sort"

	"github.com/DavidSche/raven-onnxruntime/ort"
)

// ProviderNodeStats summarizes one execution provider's pre-optimization graph
// node assignment inside an ORT session.
type ProviderNodeStats struct {
	EPName        string         `json:"ep_name"`
	SubgraphCount int            `json:"subgraph_count"`
	NodeCount     int            `json:"node_count"`
	OpCounts      map[string]int `json:"op_counts"`
}

// SessionEPStats is the EP graph-assignment snapshot for one runtime session.
// Recorded is false when the session was not created with
// "session.record_ep_graph_assignment_info" enabled (for example the default
// CPU mask decoder session), in which case Error explains why.
type SessionEPStats struct {
	Session    string              `json:"session"`
	Recorded   bool                `json:"recorded"`
	Providers  []ProviderNodeStats `json:"providers"`
	TotalNodes int                 `json:"total_nodes"`
	Error      string              `json:"error,omitempty"`
}

// NewWithEPDiagnostics creates a VLM engine exactly like New but enables ORT
// pre-optimization EP graph-assignment recording for sessions that honor the
// internal recordEPGraph switch (vision, embed_tokens, and decoder). It does
// not change execution providers, session options that affect numerics, or the
// manifest contract. The default CPU mask_decoder session keeps its historical
// creation path and is reported as unrecorded.
func NewWithEPDiagnostics(cfg Config) (*Engine, error) {
	cfg.recordEPGraph = true
	return New(cfg)
}

// EPAssignmentStats returns the ORT pre-optimization EP graph-assignment
// snapshot for the engine's sessions. It is safe on nil or destroyed engines,
// in which case an empty map is returned. Calls are serialized with Generate
// and DecodeMasks via the engine operation mutex.
func (e *Engine) EPAssignmentStats() map[string]SessionEPStats {
	out := make(map[string]SessionEPStats)
	if e == nil {
		return out
	}
	e.opMu.Lock()
	defer e.opMu.Unlock()
	if e.destroyed || e.sessions == nil {
		return out
	}
	collectSessionEPStats(out, "vision", e.sessions.visionSess)
	collectSessionEPStats(out, "embed", e.sessions.embedSess)
	collectSessionEPStats(out, "decoder", e.sessions.decoderSess)
	if e.sessions.maskSess != nil {
		if e.sessions.maskOnGPU {
			collectSessionEPStats(out, "mask_decoder", e.sessions.maskSess)
		} else {
			out["mask_decoder"] = SessionEPStats{
				Session:   "mask_decoder",
				Recorded:  false,
				Providers: make([]ProviderNodeStats, 0),
				Error:     "default CPU mask_decoder session does not enable session.record_ep_graph_assignment_info",
			}
		}
	}
	return out
}

// summariseEPAssignment aggregates ORT EP subgraph assignments by provider
// name, preserving deterministic provider and op-key ordering.
func summariseEPAssignment(subs []ort.EPAssignedSubgraph) []ProviderNodeStats {
	byEP := make(map[string]*ProviderNodeStats)
	for _, sg := range subs {
		st := byEP[sg.EPName]
		if st == nil {
			st = &ProviderNodeStats{
				EPName:   sg.EPName,
				OpCounts: make(map[string]int),
			}
			byEP[sg.EPName] = st
		}
		st.SubgraphCount++
		st.NodeCount += len(sg.Nodes)
		for _, node := range sg.Nodes {
			st.OpCounts[node.OperatorType]++
		}
	}
	names := make([]string, 0, len(byEP))
	for name := range byEP {
		names = append(names, name)
	}
	sort.Strings(names)
	out := make([]ProviderNodeStats, 0, len(names))
	for _, name := range names {
		out = append(out, *byEP[name])
	}
	return out
}

func collectSessionEPStats(out map[string]SessionEPStats, name string, sess *ort.Session) {
	if sess == nil {
		out[name] = SessionEPStats{
			Session:   name,
			Recorded:  false,
			Providers: make([]ProviderNodeStats, 0),
			Error:     "session is unavailable",
		}
		return
	}
	subs, err := sess.EPGraphAssignmentInfo()
	if err != nil {
		out[name] = SessionEPStats{
			Session:   name,
			Recorded:  false,
			Providers: make([]ProviderNodeStats, 0),
			Error:     err.Error(),
		}
		return
	}
	providers := summariseEPAssignment(subs)
	total := 0
	for i := range providers {
		total += providers[i].NodeCount
	}
	out[name] = SessionEPStats{
		Session:    name,
		Recorded:   true,
		Providers:  providers,
		TotalNodes: total,
	}
}
