package realcap

// ReportFile is the frozen JSON report emitted by tools/vlm_m63/realproto.
type ReportFile struct {
	SchemaVersion        string `json:"schema_version"`
	Tool                 string `json:"tool"`
	GeneratedAt          string `json:"generated_at"`
	SourceEnvelope       string `json:"source_envelope"`
	SourceEnvelopeSHA256 string `json:"source_envelope_sha256"`
	SourceFixtures       string `json:"source_fixtures"`
	SourceFixturesSHA256 string `json:"source_fixtures_sha256"`
	GT                   string `json:"gt"`
	GTSHA256             string `json:"gt_sha256"`
	Result
}
