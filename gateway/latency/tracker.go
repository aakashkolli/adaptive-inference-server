// Package latency provides a sliding-window p99 tracker for the PID feedback loop.
//
// The PID controller needs an accurate, noise-resistant p99 estimate — not just
// the last request's latency. A 1000-sample window gives ~10 seconds of history
// at 100 req/sec and captures the full tail distribution without stale data.
package latency

import (
	"math"
	"sort"
	"sync"
)

// Tracker maintains a fixed-size sliding window of latency samples and exposes
// percentile queries. It is safe for concurrent use.
type Tracker struct {
	mu      sync.Mutex
	samples []float64
	maxSize int
	count   int64 // total samples ever recorded (for observability)
}

// NewTracker creates a Tracker with the given window size.
// windowSize = 1000 gives ~10s of history at 100 req/sec.
func NewTracker(windowSize int) *Tracker {
	return &Tracker{
		maxSize: windowSize,
		samples: make([]float64, 0, windowSize),
	}
}

// Record adds a latency sample in milliseconds.
func (t *Tracker) Record(ms float64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.samples) >= t.maxSize {
		// Slide: drop oldest sample
		copy(t.samples, t.samples[1:])
		t.samples = t.samples[:len(t.samples)-1]
	}
	t.samples = append(t.samples, ms)
	t.count++
}

// P99 returns the 99th percentile of the current window.
// Returns 0 if no samples have been recorded.
func (t *Tracker) P99() float64 {
	return t.percentile(0.99)
}

// P95 returns the 95th percentile.
func (t *Tracker) P95() float64 {
	return t.percentile(0.95)
}

// P50 returns the median.
func (t *Tracker) P50() float64 {
	return t.percentile(0.50)
}

// Count returns the total number of samples ever recorded.
func (t *Tracker) Count() int64 {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.count
}

func (t *Tracker) percentile(p float64) float64 {
	t.mu.Lock()
	n := len(t.samples)
	if n == 0 {
		t.mu.Unlock()
		return 0
	}
	sorted := make([]float64, n)
	copy(sorted, t.samples)
	t.mu.Unlock()

	sort.Float64s(sorted)
	idx := int(math.Ceil(p*float64(n))) - 1
	if idx < 0 {
		idx = 0
	}
	return sorted[idx]
}
