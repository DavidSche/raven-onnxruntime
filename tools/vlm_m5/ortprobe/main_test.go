package main

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunUsageErrors(t *testing.T) {
	cases := []struct {
		name string
		args []string
	}{
		{"no_args", nil},
		{"missing_value", []string{"-lib"}},
		{"extra_positional", []string{"-lib", "x", "extra"}},
		{"unknown_flag", []string{"-bogus"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			if code := run(tc.args, &stdout, &stderr); code != 2 {
				t.Fatalf("exit code=%d want 2 (stderr=%q)", code, stderr.String())
			}
			if stdout.Len() != 0 {
				t.Fatalf("usage error wrote stdout=%q", stdout.String())
			}
		})
	}
}

func TestRunMissingLibrary(t *testing.T) {
	var stdout, stderr bytes.Buffer
	missing := filepath.Join(t.TempDir(), "does-not-exist.dll")
	if code := run([]string{"-lib", missing}, &stdout, &stderr); code != 1 {
		t.Fatalf("exit code=%d want 1 (stderr=%q)", code, stderr.String())
	}
	if stdout.Len() != 0 {
		t.Fatalf("load error wrote stdout=%q", stdout.String())
	}
	if !strings.Contains(stderr.String(), "ortprobe:") {
		t.Fatalf("stderr=%q does not contain ortprobe prefix", stderr.String())
	}
}
