//go:build !windows

package main

import "errors"

type processPeak struct {
	PeakWorkingSetBytes uint64
	PeakPagefileBytes   uint64
	PageFaultCount      uint64
	Samples             int
	OK                  bool
}

type processSampler struct{}

func startProcessSampler(int) *processSampler {
	return &processSampler{}
}

func (s *processSampler) stop() (processPeak, error) {
	return processPeak{}, errors.New("PSAPI process memory sampling is only supported on Windows")
}
