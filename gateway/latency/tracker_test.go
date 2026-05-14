package latency

import (
	"math"
	"sync"
	"testing"
)

func TestP99_EmptyWindow_ReturnsZero(t *testing.T) {
	tr := NewTracker(100)
	if tr.P99() != 0 {
		t.Errorf("P99 on empty tracker should be 0, got %f", tr.P99())
	}
}

func TestP99_SingleSample(t *testing.T) {
	tr := NewTracker(100)
	tr.Record(42.0)
	if tr.P99() != 42.0 {
		t.Errorf("P99 with one sample should be 42.0, got %f", tr.P99())
	}
}

func TestP99_Sorted100Samples(t *testing.T) {
	tr := NewTracker(200)
	for i := 1; i <= 100; i++ {
		tr.Record(float64(i))
	}
	// p99 of [1..100]: ceil(0.99*100)-1 = 99-1=98 -> samples[98] = 99
	p99 := tr.P99()
	if math.Abs(p99-99.0) > 1.0 {
		t.Errorf("P99 of [1..100] should be ~99, got %f", p99)
	}
}

func TestSliding_OldSamplesDropped(t *testing.T) {
	tr := NewTracker(10)
	// Fill with high values
	for i := 0; i < 10; i++ {
		tr.Record(1000.0)
	}
	// Now overwrite with low values
	for i := 0; i < 10; i++ {
		tr.Record(1.0)
	}
	p99 := tr.P99()
	if p99 > 10.0 {
		t.Errorf("Old samples should be evicted; P99 should be ~1.0, got %f", p99)
	}
}

func TestP50_P95_P99_Ordering(t *testing.T) {
	tr := NewTracker(500)
	for i := 1; i <= 100; i++ {
		tr.Record(float64(i))
	}
	p50 := tr.P50()
	p95 := tr.P95()
	p99 := tr.P99()

	if !(p50 <= p95 && p95 <= p99) {
		t.Errorf("Percentiles must be non-decreasing: p50=%f p95=%f p99=%f", p50, p95, p99)
	}
}

func TestConcurrentRecord_NoPanic(t *testing.T) {
	tr := NewTracker(100)
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func(v float64) {
			defer wg.Done()
			tr.Record(v)
			_ = tr.P99()
		}(float64(i))
	}
	wg.Wait()
}

func TestCount_TracksTotal(t *testing.T) {
	tr := NewTracker(10)
	for i := 0; i < 25; i++ {
		tr.Record(1.0)
	}
	if tr.Count() != 25 {
		t.Errorf("Count should track all records (including evicted), got %d", tr.Count())
	}
}
