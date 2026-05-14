package control

import (
	"sync/atomic"
	"testing"
	"time"
)

func TestShadowRouter_AgreementRate_NoSamples(t *testing.T) {
	sr := NewShadowRouter(1.0, "int8", func(texts []string, variant string) ([]string, error) {
		return texts, nil
	})
	if sr.AgreementRate() != 1.0 {
		t.Error("AgreementRate with no samples should return 1.0 (optimistic)")
	}
}

func TestShadowRouter_Agreement_AllMatch(t *testing.T) {
	sr := NewShadowRouter(1.0, "int8", func(texts []string, variant string) ([]string, error) {
		classes := make([]string, len(texts))
		for i := range classes {
			classes[i] = "positive"
		}
		return classes, nil
	})

	sr.MaybeShadow([]string{"a", "b"}, []string{"positive", "positive"})

	// Wait for async goroutine
	deadline := time.Now().Add(500 * time.Millisecond)
	for sr.TotalShadowed.Load() < 2 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}

	if sr.AgreementRate() != 1.0 {
		t.Errorf("all-match shadow should give 1.0 agreement, got %.2f", sr.AgreementRate())
	}
}

func TestShadowRouter_Agreement_NoMatch(t *testing.T) {
	sr := NewShadowRouter(1.0, "int8", func(texts []string, variant string) ([]string, error) {
		return []string{"negative"}, nil
	})

	sr.MaybeShadow([]string{"a"}, []string{"positive"})

	deadline := time.Now().Add(500 * time.Millisecond)
	for sr.TotalShadowed.Load() < 1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}

	if sr.AgreementRate() != 0.0 {
		t.Errorf("no-match shadow should give 0.0 agreement, got %.2f", sr.AgreementRate())
	}
}

func TestShadowRouter_ZeroSampleRate_NeverFires(t *testing.T) {
	var called atomic.Int64
	sr := NewShadowRouter(0.0, "int8", func(texts []string, variant string) ([]string, error) {
		called.Add(1)
		return texts, nil
	})

	for i := 0; i < 100; i++ {
		sr.MaybeShadow([]string{"text"}, []string{"positive"})
	}
	time.Sleep(50 * time.Millisecond)

	if called.Load() != 0 {
		t.Errorf("SampleRate=0 should never fire shadow inference, got %d calls", called.Load())
	}
}

func TestShadowRouter_ResultCh_Receives(t *testing.T) {
	sr := NewShadowRouter(1.0, "int8", func(texts []string, variant string) ([]string, error) {
		return []string{"positive"}, nil
	})

	sr.MaybeShadow([]string{"hello"}, []string{"positive"})

	select {
	case result := <-sr.ResultCh:
		if !result.Agreed {
			t.Error("expected Agreed=true for matching classes")
		}
	case <-time.After(500 * time.Millisecond):
		t.Error("timed out waiting for shadow result on ResultCh")
	}
}
