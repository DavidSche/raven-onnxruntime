//go:build !windows

package main

import "errors"

func readProcessCounters() (processCounters, error) {
	return processCounters{}, errors.New("process memory sampling requires Windows")
}
