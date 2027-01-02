package gate

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
)

func readSource(repoRoot, rel string) ([]byte, FileRef, error) {
	raw, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(rel)))
	if err != nil {
		return nil, FileRef{}, fmt.Errorf("read %s: %w", rel, err)
	}
	sum := sha256.Sum256(raw)
	return raw, FileRef{
		Path:   rel,
		Bytes:  int64(len(raw)),
		SHA256: hex.EncodeToString(sum[:]),
	}, nil
}

func buildSources(repoRoot string) ([]FileRef, []byte, map[string][]byte, error) {
	rels := []string{
		ManifestFixtureRel,
		M5ORTMatrixRel,
		M31CrossTaskProfileRel,
		M35CUDAL5ReportRel,
		M37BenchmarkReportRel,
	}
	refs := make([]FileRef, 0, len(rels))
	raws := make(map[string][]byte, len(rels))
	var fixtureRaw []byte
	for _, rel := range rels {
		raw, ref, err := readSource(repoRoot, rel)
		if err != nil {
			return nil, nil, nil, err
		}
		refs = append(refs, ref)
		raws[rel] = raw
		if rel == ManifestFixtureRel {
			fixtureRaw = raw
		}
	}
	return refs, fixtureRaw, raws, nil
}
