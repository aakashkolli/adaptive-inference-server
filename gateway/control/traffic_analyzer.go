package control

import (
	"math"
	"sync"
	"time"
)

// TrafficRegime classifies current request arrival patterns.
type TrafficRegime int

const (
	RegimeLow    TrafficRegime = iota // < 100 req/sec — switch to INT8 to save cost
	RegimeSteady                      // 100–1000 req/sec, stable CoV
	RegimeBurst                       // > 1000 req/sec OR high CoV — switch to FP32 for accuracy
)

func (r TrafficRegime) String() string {
	switch r {
	case RegimeLow:
		return "low"
	case RegimeSteady:
		return "steady"
	case RegimeBurst:
		return "burst"
	default:
		return "unknown"
	}
}

// TrafficAnalyzer tracks request arrival rate using EMA and detects burstiness
// using the coefficient of variation (CoV) of inter-arrival times.
//
// EMA alpha = 0.1: slow-moving, noise-tolerant. Increasing to 0.5 makes the
// regime flip on every burst spike, causing model churn.
//
// CoV > 2.0 = bursty: even at moderate average rate, high variance in arrivals
// means the system needs larger batch capacity (FP32/BURST regime).
type TrafficAnalyzer struct {
	mu sync.Mutex

	emaRate  float64
	emaAlpha float64 // 0.1

	arrivals        []float64 // inter-arrival times in seconds
	maxWindow       int       // 100 samples
	lastRequestTime time.Time

	regime TrafficRegime
}

// NewTrafficAnalyzer creates a TrafficAnalyzer with tuned defaults.
func NewTrafficAnalyzer() *TrafficAnalyzer {
	return &TrafficAnalyzer{
		emaAlpha:  0.1,
		maxWindow: 100,
	}
}

// OnRequest is called on every incoming request. It updates EMA rate and regime.
func (t *TrafficAnalyzer) OnRequest() {
	t.mu.Lock()
	defer t.mu.Unlock()

	now := time.Now()
	if !t.lastRequestTime.IsZero() {
		dt := now.Sub(t.lastRequestTime).Seconds()
		if dt > 0 {
			t.arrivals = append(t.arrivals, dt)
			if len(t.arrivals) > t.maxWindow {
				t.arrivals = t.arrivals[1:]
			}
			instantRate := 1.0 / dt
			t.emaRate = t.emaAlpha*instantRate + (1-t.emaAlpha)*t.emaRate
		}
	}
	t.lastRequestTime = now
	t.updateRegime()
}

// CurrentRegime returns the current classified traffic regime.
func (t *TrafficAnalyzer) CurrentRegime() TrafficRegime {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.regime
}

// EMARate returns the current exponential moving average request rate (req/sec).
func (t *TrafficAnalyzer) EMARate() float64 {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.emaRate
}

// forceRate is a test helper: directly sets the EMA rate and re-evaluates regime.
func (t *TrafficAnalyzer) forceRate(rate float64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.emaRate = rate
	t.updateRegime()
}

// updateRegime must be called with t.mu held.
func (t *TrafficAnalyzer) updateRegime() {
	cov := coefficientOfVariation(t.arrivals)
	switch {
	case t.emaRate > 1000 || cov > 2.0:
		t.regime = RegimeBurst
	case t.emaRate < 100:
		t.regime = RegimeLow
	default:
		t.regime = RegimeSteady
	}
}

// coefficientOfVariation computes std/mean. Returns 0 if fewer than 10 samples
// (insufficient data to classify burstiness reliably).
func coefficientOfVariation(samples []float64) float64 {
	if len(samples) < 10 {
		return 0
	}
	mean := average(samples)
	if mean == 0 {
		return 0
	}
	variance := 0.0
	for _, v := range samples {
		d := v - mean
		variance += d * d
	}
	variance /= float64(len(samples))
	return math.Sqrt(variance) / mean
}

func average(s []float64) float64 {
	if len(s) == 0 {
		return 0
	}
	sum := 0.0
	for _, v := range s {
		sum += v
	}
	return sum / float64(len(s))
}
