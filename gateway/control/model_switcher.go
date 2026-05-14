package control

import (
	"errors"
	"fmt"
	"log"
	"sync/atomic"
	"time"
)

// SwitchState is the state machine for hitless model switching.
type SwitchState int32

const (
	StateServing      SwitchState = iota // normal operation — hot path active
	StateLoadingNew                      // new model loading; old model still serving
	StateDraining                        // no new requests routed to old model
	StateSwitching                       // atomic pointer swap in progress
	StateUnloadingOld                    // old model memory being freed
)

var (
	// ErrInsufficientMemory is returned when canSwitch() fails.
	// The switch is aborted before any load attempt (invariant 2).
	ErrInsufficientMemory = errors.New("insufficient GPU memory for model switch")

	// ErrSwitchInProgress is returned when a concurrent switch is attempted.
	ErrSwitchInProgress = errors.New("model switch already in progress")

	// ErrDraining is returned when Infer() is called during the drain phase.
	ErrDraining = errors.New("server draining in-flight requests, rejecting new request")
)

// modelSizes maps variant name -> GPU memory required in bytes.
var modelSizes = map[string]uint64{
	"fp32": 268 * 1024 * 1024,
	"fp16": 134 * 1024 * 1024,
	"int8": 71 * 1024 * 1024,
}

// InferFunc is the actual inference function, injected at construction.
// In production this calls the gRPC executor. In tests it's a mock.
type InferFunc func(texts []string, variant string) ([]string, error)

// ModelSwitcher implements the hitless switch state machine from PRD.md M1-B.
//
// The hot path (Infer) is lock-free: it uses only atomic operations.
// The control path (Switch) uses CAS to prevent concurrent switches.
//
// Invariants enforced:
//  2. canSwitch() checked before any model load
//  3. inFlightCount reaches 0 before atomic swap (or 500ms timeout)
//  4. activeVariant is never nil — always holds a valid string
type ModelSwitcher struct {
	activeVariant atomic.Value // stores string (variant name)
	switchState   atomic.Int32
	inFlightCount atomic.Int64
	gpuMemTotal   uint64
	gpuMemUsed    atomic.Uint64
	inferFn       InferFunc
}

// NewModelSwitcher creates a switcher starting in StateServing with FP32 loaded.
func NewModelSwitcher(gpuMemTotal uint64, inferFn InferFunc) *ModelSwitcher {
	ms := &ModelSwitcher{
		gpuMemTotal: gpuMemTotal,
		inferFn:     inferFn,
	}
	// Invariant 4: activeVariant is set before returning — never nil.
	ms.activeVariant.Store("fp32")
	ms.gpuMemUsed.Store(modelSizes["fp32"])
	return ms
}

// Switch transitions from the current variant to target using the 5-step state machine.
//
// Pre-condition: canSwitch() MUST return true before initiating any load.
// This is checked first — if it fails, the function returns immediately
// without touching any model memory (invariant 2).
func (m *ModelSwitcher) Switch(target string) error {
	// Invariant 2: memory check BEFORE any load attempt.
	if !m.canSwitch(target) {
		return ErrInsufficientMemory
	}

	// Only one switch may be in progress at a time.
	if !m.switchState.CompareAndSwap(int32(StateServing), int32(StateLoadingNew)) {
		return ErrSwitchInProgress
	}

	// Step 1: "Load" new model. In production this calls loadONNXSession().
	// We account for the memory immediately.
	targetSize, ok := modelSizes[target]
	if !ok {
		m.switchState.Store(int32(StateServing))
		return fmt.Errorf("unknown variant: %s", target)
	}
	m.gpuMemUsed.Add(targetSize)

	// Step 2: Stop routing new requests to old model.
	m.switchState.Store(int32(StateDraining))

	// Step 3: Wait for in-flight requests to complete.
	// Hard timeout: 500ms. After this we accept a brief latency spike.
	deadline := time.Now().Add(500 * time.Millisecond)
	for m.inFlightCount.Load() > 0 {
		if time.Now().After(deadline) {
			log.Printf("WARN: drain timeout during switch to %s; forcing switch", target)
			break
		}
		time.Sleep(1 * time.Millisecond)
	}

	// Step 4: Atomic pointer swap — no window where activeVariant is invalid.
	m.switchState.Store(int32(StateSwitching))
	old := m.activeVariant.Swap(target).(string)
	// After this line: all new Infer() calls use the new variant.

	// Step 5: Free old model memory.
	m.switchState.Store(int32(StateUnloadingOld))
	if oldSize, ok := modelSizes[old]; ok {
		used := m.gpuMemUsed.Load()
		if used >= oldSize {
			m.gpuMemUsed.Store(used - oldSize)
		}
	}

	m.switchState.Store(int32(StateServing))
	log.Printf("INFO: model switch complete %s -> %s", old, target)
	return nil
}

// canSwitch returns true if sufficient GPU memory is available to load target
// alongside the current model, with a 20% safety margin for ONNX Runtime overhead.
func (m *ModelSwitcher) canSwitch(target string) bool {
	size, ok := modelSizes[target]
	if !ok {
		return false
	}
	available := m.gpuMemTotal - m.gpuMemUsed.Load()
	// 20% margin prevents OOM from ONNX Runtime allocation overhead.
	margin := uint64(float64(m.gpuMemTotal) * 0.20)
	return available >= size+margin
}

// Infer runs inference on the currently active variant.
// It is lock-free: uses only atomic reads for both state and variant.
//
// inFlightCount is incremented atomically BEFORE the state check,
// ensuring Switch() sees it in the drain loop.
func (m *ModelSwitcher) Infer(texts []string) ([]string, error) {
	m.inFlightCount.Add(1)
	defer m.inFlightCount.Add(-1)

	// Reject requests during drain phase (invariant 3).
	if SwitchState(m.switchState.Load()) == StateDraining {
		return nil, ErrDraining
	}

	variant := m.activeVariant.Load().(string)
	if m.inferFn == nil {
		return nil, fmt.Errorf("no inference function configured")
	}
	return m.inferFn(texts, variant)
}

// ActiveVariant returns the current model variant name.
func (m *ModelSwitcher) ActiveVariant() string {
	return m.activeVariant.Load().(string)
}

// SwitchStateValue returns the current switch state (for metrics).
func (m *ModelSwitcher) SwitchStateValue() SwitchState {
	return SwitchState(m.switchState.Load())
}
