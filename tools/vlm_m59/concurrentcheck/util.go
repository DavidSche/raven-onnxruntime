package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
)

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func hashTokenIDs(ids []int) string {
	raw, err := json.Marshal(ids)
	if err != nil {
		return ""
	}
	return sha256Hex(raw)
}

func round6(v float64) float64 {
	r := math.Round(v*1e6) / 1e6
	if r == 0 {
		return 0
	}
	return r
}

func finitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func finiteNonNeg(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0
}

func sameInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func baselineMean(calls []callRecord) float64 {
	if len(calls) == 0 {
		return 0
	}
	sum := 0.0
	for _, c := range calls {
		sum += c.LatencyMS
	}
	return round6(sum / float64(len(calls)))
}

func deriveLatency(calls []callRecord) latencyRecord {
	n := len(calls)
	out := latencyRecord{Count: n}
	if n == 0 {
		return out
	}
	lat := make([]float64, 0, n)
	sum := 0.0
	tpsSum := 0.0
	for _, c := range calls {
		lat = append(lat, c.LatencyMS)
		sum += c.LatencyMS
		tpsSum += c.DecodeTokensPerSecond
	}
	sorted := append([]float64(nil), lat...)
	for i := 1; i < len(sorted); i++ {
		for j := i; j > 0 && sorted[j] < sorted[j-1]; j-- {
			sorted[j], sorted[j-1] = sorted[j-1], sorted[j]
		}
	}
	quant := func(p float64) float64 {
		idx := int(math.Ceil(p*float64(n))) - 1
		if idx < 0 {
			idx = 0
		}
		if idx >= n {
			idx = n - 1
		}
		return sorted[idx]
	}
	out.MinMS = round6(sorted[0])
	out.P50MS = round6(quant(0.50))
	out.P90MS = round6(quant(0.90))
	out.P95MS = round6(quant(0.95))
	out.P99MS = round6(quant(0.99))
	out.MaxMS = round6(sorted[n-1])
	out.MeanMS = round6(sum / float64(n))
	out.TotalMS = round6(sum)
	out.P95OverP50 = round6(out.P95MS / out.P50MS)
	out.DecodeTokensPerSecondMean = round6(tpsSum / float64(n))
	return out
}

func callFieldsMatch(c callRecord, spec fixtureSpec) bool {
	if c.Error != "" || spec.TokenSHA == "" || spec.GeneratedTokens <= 0 {
		return false
	}
	tokens := expectedTokensForSpec(spec)
	if c.TokenCount != len(c.TokenIDs) || !sameInts(c.TokenIDs, tokens) || len(c.TokenIDs) != spec.GeneratedTokens {
		return false
	}
	if c.TokenIDsSHA256 != spec.TokenSHA || c.TokenIDsSHA256 != hashTokenIDs(c.TokenIDs) {
		return false
	}
	if c.TextSHA256 != sha256Hex([]byte(c.Text)) || c.TextSHA256 != spec.TextSHA {
		return false
	}
	return c.PromptTokens == spec.PromptTokens &&
		c.ImageTokens == spec.ImageTokens &&
		c.GeneratedTokens == spec.GeneratedTokens &&
		c.PrefillChunks == spec.PrefillChunks &&
		c.FinishReason == spec.FinishReason &&
		finitePositive(c.LatencyMS) &&
		finiteNonNeg(c.PrefillMS) &&
		finiteNonNeg(c.DecodeMS) &&
		finitePositive(c.DecodeTokensPerSecond)
}
