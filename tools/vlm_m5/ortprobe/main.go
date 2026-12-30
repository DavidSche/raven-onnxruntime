// Command ortprobe loads one ONNX Runtime shared library through the binding
// layer and prints the reported runtime version and negotiated C API version as
// a single JSON object. It is used by tools/vlm_m5/11_ort_dll_matrix.py to
// build the multi-DLL compatibility matrix without hard-coding versions from
// directory names.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"

	"github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/ort/ortlog"
)

const probeUsage = "usage: ortprobe -lib PATH"

type probeResult struct {
	Library    string `json:"library"`
	Version    string `json:"version"`
	APIVersion int    `json:"api_version"`
	Alive      bool   `json:"alive"`
}

// discardLogger keeps the command's stdout reserved for the JSON result; the
// binding layer's default logger writes informational messages to stdout.
type discardLogger struct {
	logger *log.Logger
}

func newDiscardLogger() *discardLogger {
	return &discardLogger{logger: log.New(io.Discard, "", 0)}
}

func (d *discardLogger) write(msg string, keysAndValues ...interface{}) {
	args := append([]interface{}{msg}, keysAndValues...)
	_ = d.logger.Output(2, fmt.Sprintln(args...))
}

func (d *discardLogger) Debugw(msg string, keysAndValues ...interface{}) {
	d.write(msg, keysAndValues...)
}
func (d *discardLogger) Infow(msg string, keysAndValues ...interface{}) {
	d.write(msg, keysAndValues...)
}
func (d *discardLogger) Warnw(msg string, keysAndValues ...interface{}) {
	d.write(msg, keysAndValues...)
}
func (d *discardLogger) Errorw(msg string, keysAndValues ...interface{}) {
	d.write(msg, keysAndValues...)
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("ortprobe", flag.ContinueOnError)
	fs.SetOutput(stderr)
	lib := fs.String("lib", "", "path to the ONNX Runtime shared library")
	if err := fs.Parse(args); err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stderr, probeUsage)
		}
		return 2
	}
	if *lib == "" || fs.NArg() != 0 {
		fmt.Fprintln(stderr, probeUsage)
		return 2
	}
	ortlog.SetLogger(newDiscardLogger())
	eng, err := ort.NewEngine(*lib)
	if err != nil {
		fmt.Fprintf(stderr, "ortprobe: %v\n", err)
		return 1
	}
	defer eng.Destroy()
	res := probeResult{
		Library:    *lib,
		Version:    eng.GetVersion(),
		APIVersion: int(eng.GetApiVersion()),
		Alive:      eng.IsAlive(),
	}
	if res.Version == "" || res.Version == "unknown" || res.APIVersion <= 0 || !res.Alive {
		fmt.Fprintf(stderr, "ortprobe: invalid engine state: version=%q api_version=%d alive=%v\n", res.Version, res.APIVersion, res.Alive)
		return 1
	}
	if err := json.NewEncoder(stdout).Encode(res); err != nil {
		fmt.Fprintf(stderr, "ortprobe: encode result: %v\n", err)
		return 1
	}
	return 0
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}
