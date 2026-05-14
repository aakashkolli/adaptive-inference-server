package control

// ANTI-VIBE GATE — TrafficAnalyzer
// 1. INVARIANTS: EMA smooths instantaneous rate; CoV detects bursty arrivals
//    even at moderate average rates. Regime drives model variant selection.
// 2. CRASH SAFETY: All state in-memory; reset on restart is acceptable
//    (regime defaults to LOW which picks INT8 — safe conservative choice).
// 3. CONTENTION: OnRequest() holds mutex briefly; O(window) for CoV but
//    window=100 is bounded. EMARate() and CurrentRegime() are O(1).
// 4. ADVERSARIAL:
//    (a) Single request: CoV returns 0 (< 10 samples) — no panic, no crash
//    (b) dt=0 between two calls: skipped (guard in OnRequest)
//    (c) forceRate(2000): regime = BURST immediately
// 5. OBSERVABILITY: traffic_regime label on all metrics tracks transitions.

import (
	"testing"
	"time"
)

func TestRegimeLow_FewRequests(t *testing.T) {
	ta := NewTrafficAnalyzer()
	ta.forceRate(50.0)
	if ta.CurrentRegime() != RegimeLow {
		t.Errorf("expected RegimeLow at 50 req/sec, got %v", ta.CurrentRegime())
	}
}

func TestRegimeBurst_HighRate(t *testing.T) {
	ta := NewTrafficAnalyzer()
	ta.forceRate(2000.0)
	if ta.CurrentRegime() != RegimeBurst {
		t.Errorf("expected RegimeBurst at 2000 req/sec, got %v", ta.CurrentRegime())
	}
}

func TestRegimeSteady_ModerateRate(t *testing.T) {
	ta := NewTrafficAnalyzer()
	ta.forceRate(500.0)
	if ta.CurrentRegime() != RegimeSteady {
		t.Errorf("expected RegimeSteady at 500 req/sec, got %v", ta.CurrentRegime())
	}
}

func TestOnRequest_SingleRequest_NoPanic(t *testing.T) {
	ta := NewTrafficAnalyzer()
	// A single request should not panic (CoV returns 0 with < 10 samples)
	ta.OnRequest()
	_ = ta.CurrentRegime() // must not panic
}

func TestOnRequest_RapidRequests_EMAIncreases(t *testing.T) {
	ta := NewTrafficAnalyzer()
	// Feed rapid requests to drive EMA rate up
	for i := 0; i < 50; i++ {
		ta.OnRequest()
		time.Sleep(500 * time.Microsecond) // ~2000 req/sec
	}
	if ta.EMARate() < 100 {
		t.Errorf("EMARate should rise above 100 req/sec under rapid fire, got %.1f", ta.EMARate())
	}
}

func TestCoV_ReturnsZeroUnder10Samples(t *testing.T) {
	result := coefficientOfVariation([]float64{1.0, 2.0, 3.0})
	if result != 0 {
		t.Errorf("CoV with <10 samples should return 0, got %f", result)
	}
}

func TestCoV_UniformInterarrivals_LowCoV(t *testing.T) {
	// Uniform spacing -> CoV ≈ 0
	samples := make([]float64, 20)
	for i := range samples {
		samples[i] = 0.001 // 1ms spacing
	}
	cov := coefficientOfVariation(samples)
	if cov > 0.01 {
		t.Errorf("uniform inter-arrivals should give CoV ≈ 0, got %f", cov)
	}
}

func TestRegimeString(t *testing.T) {
	if RegimeLow.String() != "low" {
		t.Errorf("RegimeLow.String() = %q", RegimeLow.String())
	}
	if RegimeBurst.String() != "burst" {
		t.Errorf("RegimeBurst.String() = %q", RegimeBurst.String())
	}
	if RegimeSteady.String() != "steady" {
		t.Errorf("RegimeSteady.String() = %q", RegimeSteady.String())
	}
}
