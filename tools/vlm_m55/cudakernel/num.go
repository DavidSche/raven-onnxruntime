package main

import "math"

func mathAbs(v float64) float64 { return math.Abs(v) }
func mathBits(v float32) uint32 { return math.Float32bits(v) }
func mathIsNaN(v float32) bool  { return math.IsNaN(float64(v)) }
