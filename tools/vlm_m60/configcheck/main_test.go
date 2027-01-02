package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRepositoryConfigContract(t *testing.T) {
	root := filepath.Join("..", "..", "..")
	if err := run(root); err != nil {
		t.Fatalf("run(%q): %v", root, err)
	}
}

func TestValidateManifestMutations(t *testing.T) {
	root := filepath.Join("..", "..", "..")
	good, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(manifest2BPath)))
	if err != nil {
		t.Fatal(err)
	}
	if err := validateManifest(good, manifest2BSHA, canonicalMinPixels, canonicalMaxPixels); err != nil {
		t.Fatalf("baseline manifest rejected: %v", err)
	}
	cases := []struct {
		name string
		old  string
		new  string
	}{
		{name: "min_pixels changed", old: `"min_pixels": 16384`, new: `"min_pixels": 65536`},
		{name: "max_pixels changed", old: `"max_pixels": 2073600`, new: `"max_pixels": 16777216`},
		{name: "processor_config min changed", old: `"processor_config_min_pixels": 65536`, new: `"processor_config_min_pixels": 16384`},
		{name: "params min changed", old: "\"max_new_tokens\": 4096,\n    \"min_pixels\": 16384", new: "\"max_new_tokens\": 4096,\n    \"min_pixels\": 65536"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mutated := strings.Replace(string(good), tc.old, tc.new, 1)
			if mutated == string(good) {
				t.Fatalf("mutation pattern %q not found", tc.old)
			}
			if err := validateManifest([]byte(mutated), sha256Hex([]byte(mutated)), canonicalMinPixels, canonicalMaxPixels); err == nil {
				t.Fatal("mutated manifest fields unexpectedly accepted")
			}
		})
	}
}

func TestValidateCompanionMutations(t *testing.T) {
	root := filepath.Join("..", "..", "..")
	fixture, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(companionPath)))
	if err != nil {
		t.Fatal(err)
	}
	legacy, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(legacyGoldenPath)))
	if err != nil {
		t.Fatal(err)
	}
	if err := validateCompanionBytes(fixture, legacy); err != nil {
		t.Fatalf("baseline companion rejected: %v", err)
	}
	cases := []struct {
		name string
		old  string
		new  string
	}{
		{name: "fixture min_pixels changed", old: `"min_pixels": 16384`, new: `"min_pixels": 65536`},
		{name: "manifest hash changed", old: manifest2BSHA, new: strings.Repeat("0", 64)},
		{name: "legacy hash changed", old: legacyGoldenSHA, new: strings.Repeat("0", 64)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mutated := strings.Replace(string(fixture), tc.old, tc.new, 1)
			if mutated == string(fixture) {
				t.Fatalf("mutation pattern %q not found", tc.old)
			}
			if err := validateCompanionBytes([]byte(mutated), legacy); err == nil {
				t.Fatal("mutated companion unexpectedly accepted")
			}
		})
	}
	t.Run("legacy golden bytes changed", func(t *testing.T) {
		mutatedLegacy := append([]byte(nil), legacy...)
		mutatedLegacy[0] ^= 0xff
		if err := validateCompanionBytes(fixture, mutatedLegacy); err == nil {
			t.Fatal("mutated legacy golden unexpectedly accepted")
		}
	})
}
