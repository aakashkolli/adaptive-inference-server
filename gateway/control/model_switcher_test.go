package control

// ANTI-VIBE GATE — ModelSwitcher
// 1. INVARIANTS:
//    (2) canSwitch() checked BEFORE any load — if it fails, function returns immediately.
//    (3) inFlightCount reaches 0 before atomic swap (or 500ms timeout).
//    (4) activeVariant is never nil — initialized to "fp32" in NewModelSwitcher.
// 2. CRASH SAFETY: If crash during StateLoadingNew, gpuMemUsed is over-counted but
//    old model is still active (activeVariant unchanged). On restart, memory is recounted.
// 3. CONTENTION: Infer() uses only atomic reads — zero locks on hot path. O(1).
//    Switch() uses CAS, so only one switch runs at a time. inFlightCount is atomic int64.
// 4. ADVERSARIAL:
//    (a) Switch with insufficient GPU memory -> ErrInsufficientMemory, no load initiated
//    (b) Concurrent Switch() calls -> second returns ErrSwitchInProgress immediately
//    (c) Infer() during StateDraining -> ErrDraining (not a crash or nil deref)
// 5. OBSERVABILITY: model_variant_active label changes atomically; switch duration
//    is measured as time between StateLoadingNew and StateServing.

import (
	"errors"
	"sync"
	"testing"
	"time"
)

const (
	gpu4GB   = uint64(4 * 1024 * 1024 * 1024)
	gpu500MB = uint64(500 * 1024 * 1024)
)

func TestCanSwitch_InsufficientMemory_ReturnsError(t *testing.T) {
	// 500MB GPU, 450MB used -> only 50MB free.
	// INT8 = 71MB + 20% margin of 500MB = 71MB + 100MB = 171MB needed.
	// 50MB available < 171MB required -> must fail.
	ms := NewModelSwitcher(gpu500MB, nil)
	ms.gpuMemUsed.Store(450 * 1024 * 1024)

	err := ms.Switch("int8")
	if !errors.Is(err, ErrInsufficientMemory) {
		t.Errorf("expected ErrInsufficientMemory, got %v", err)
	}
}

func TestCanSwitch_SufficientMemory_Succeeds(t *testing.T) {
	// 4GB GPU, 268MB used (fp32 loaded). Switching to fp16 (134MB).
	// Available: 4096MB - 268MB = 3828MB. Need: 134MB + 819MB (20%) = 953MB. OK.
	ms := NewModelSwitcher(gpu4GB, nil)

	err := ms.Switch("fp16")
	if err != nil {
		t.Errorf("expected successful switch on 4GB GPU, got %v", err)
	}
	if ms.ActiveVariant() != "fp16" {
		t.Errorf("expected active variant fp16, got %s", ms.ActiveVariant())
	}
}

func TestVariantNeverNil_AtInit(t *testing.T) {
	// Invariant 4: activeVariant must be set before NewModelSwitcher returns.
	ms := NewModelSwitcher(gpu4GB, nil)
	v := ms.activeVariant.Load()
	if v == nil {
		t.Error("activeVariant must never be nil (invariant 4)")
	}
	if ms.ActiveVariant() == "" {
		t.Error("ActiveVariant() returned empty string — must be a valid variant name")
	}
}

func TestConcurrentSwitch_SecondReturnsInProgress(t *testing.T) {
	ms := NewModelSwitcher(gpu4GB, nil)
	// Force state to LoadingNew (as if a switch is in progress)
	ms.switchState.Store(int32(StateLoadingNew))

	err := ms.Switch("fp16")
	if !errors.Is(err, ErrSwitchInProgress) {
		t.Errorf("expected ErrSwitchInProgress when already switching, got %v", err)
	}
}

func TestInferDuringDraining_ReturnsErrDraining(t *testing.T) {
	ms := NewModelSwitcher(gpu4GB, nil)
	ms.switchState.Store(int32(StateDraining))

	_, err := ms.Infer([]string{"test"})
	if !errors.Is(err, ErrDraining) {
		t.Errorf("expected ErrDraining during drain phase, got %v", err)
	}
}

func TestInFlight_TrackedAtomically(t *testing.T) {
	// inFlightCount must be incremented before state check in Infer().
	// This test verifies the count is non-zero while Infer() is executing.
	var peakInFlight int64
	var ms *ModelSwitcher
	ms = NewModelSwitcher(gpu4GB, func(texts []string, variant string) ([]string, error) {
		// Read inFlightCount while inside Infer() — must be >= 1
		count := ms.inFlightCount.Load()
		if count > peakInFlight {
			peakInFlight = count
		}
		return []string{"positive"}, nil
	})

	var wg sync.WaitGroup
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = ms.Infer([]string{"text"})
		}()
	}
	wg.Wait()

	if peakInFlight < 1 {
		t.Errorf("inFlightCount was never incremented during Infer(); got peak=%d", peakInFlight)
	}
}

func TestSwitch_VariantUpdatedAfterSwap(t *testing.T) {
	ms := NewModelSwitcher(gpu4GB, nil)
	if err := ms.Switch("int8"); err != nil {
		t.Fatalf("unexpected switch error: %v", err)
	}
	if ms.ActiveVariant() != "int8" {
		t.Errorf("expected int8 after switch, got %s", ms.ActiveVariant())
	}
}

func TestSwitch_MemoryAccountedCorrectly(t *testing.T) {
	ms := NewModelSwitcher(gpu4GB, nil)
	initialUsed := ms.gpuMemUsed.Load()

	if err := ms.Switch("int8"); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// After fp32->int8: gpuMemUsed should decrease (int8 < fp32)
	finalUsed := ms.gpuMemUsed.Load()
	if finalUsed >= initialUsed {
		t.Errorf("GPU memory should decrease after switching from fp32 to int8: initial=%d final=%d",
			initialUsed, finalUsed)
	}
}

func TestDrainTimeout_ProceedsAfter500ms(t *testing.T) {
	// Simulate a request that holds inFlightCount > 0 indefinitely.
	// The switch must complete within ~600ms despite the stuck inFlight count.
	ms := NewModelSwitcher(gpu4GB, nil)
	ms.inFlightCount.Add(1) // simulate stuck in-flight

	start := time.Now()
	err := ms.Switch("fp16")
	elapsed := time.Since(start)

	// Switch should have timed out the drain and proceeded
	// Error is nil because the switch completes (just with a drain timeout warning)
	if err != nil {
		t.Errorf("switch with drain timeout should succeed (with warning), got: %v", err)
	}
	if elapsed < 450*time.Millisecond {
		t.Errorf("drain timeout should have taken ~500ms, elapsed=%v", elapsed)
	}
	if elapsed > 2*time.Second {
		t.Errorf("switch took too long: %v", elapsed)
	}

	// Decrement the stuck counter we added
	ms.inFlightCount.Add(-1)
}
