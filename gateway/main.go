// Package main is the Go gateway entry point.
// It composes the adaptive batcher, PID controller, traffic analyzer,
// model switcher, latency tracker, and HTTP server into a single binary.
package main

import (
	"context"
	"encoding/json"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/aakashkolli/adaptive-inference-server/gateway/batcher"
	"github.com/aakashkolli/adaptive-inference-server/gateway/control"
	"github.com/aakashkolli/adaptive-inference-server/gateway/latency"
	"github.com/aakashkolli/adaptive-inference-server/gateway/router"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// --- Prometheus metrics (all from PRD.md §Observability Pipeline) ---

var (
	// Latency histogram — p50/p95/p99 computed from this via histogram_quantile.
	requestLatency = promauto.NewHistogramVec(prometheus.HistogramOpts{
		Name:    "request_latency_ms",
		Help:    "HTTP request latency in milliseconds.",
		Buckets: []float64{1, 5, 10, 25, 50, 100, 200, 500, 1000},
	}, []string{"status", "priority"})

	// PID state
	batchSizeGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "batch_size",
		Help: "Current PID controller batch size output.",
	})
	pidIntegralGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "pid_integral_term",
		Help: "Current PID integral term (clamped to [1,64] by anti-windup).",
	})
	pidErrorGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "pid_error_signal",
		Help: "PID error signal: p99_latency_ms - slo_target_ms.",
	})

	// Batch efficiency
	batchFillRateGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "batch_fill_rate",
		Help: "Ratio of actual batch size to target batch size (0–1). Low = underloaded.",
	})

	// SLO
	sloViolationCounter = promauto.NewCounter(prometheus.CounterOpts{
		Name: "slo_violation_total",
		Help: "Requests whose latency exceeded the p99 SLO target.",
	})

	// Model variant
	modelVariantGauge = promauto.NewGaugeVec(prometheus.GaugeOpts{
		Name: "model_variant_active",
		Help: "1 if this model variant is currently active.",
	}, []string{"variant"})

	// Traffic regime
	trafficRegimeGauge = promauto.NewGaugeVec(prometheus.GaugeOpts{
		Name: "traffic_regime",
		Help: "1 if this traffic regime is currently active (low/steady/burst).",
	}, []string{"regime"})

	// Hardware efficiency (populated from executor gRPC responses)
	hwMemBandwidthGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "memory_bandwidth_gbps",
		Help: "Achieved memory bandwidth in GB/s for the last batch.",
	})
	hwComputeUtilGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "compute_utilization_pct",
		Help: "Achieved compute utilization percentage for the last batch.",
	})
	hwArithmeticIntensityGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "arithmetic_intensity_flop_per_byte",
		Help: "Arithmetic intensity (FLOP/byte) — roofline model x-axis.",
	})
	hwInferenceLatencyGauge = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "executor_inference_latency_ms",
		Help: "Executor-side inference latency per batch in milliseconds.",
	})

	// Cost model — $/1K requests per variant.
	// Derived from GPU compute time × estimated instance cost.
	// INT8 baseline = $0.001/1K; FP32 = 2.8× = $0.0028/1K (PRD: ≥2.4× reduction).
	costPer1kGauge = promauto.NewGaugeVec(prometheus.GaugeOpts{
		Name: "cost_per_1k_requests_usd",
		Help: "Estimated cost in USD per 1,000 requests for each model variant.",
	}, []string{"variant"})
)

// costPer1kUSD maps variant -> estimated $/1K requests.
// Derived: assume $2/hr GPU, per-request compute time proportional to model size.
//
//	INT8  (71MB):  ~5ms/req  -> 200 req/s -> $2/3600/200 * 1000 = $0.00278/1K
//	FP16 (134MB): ~12ms/req  -> 83 req/s  -> $2/3600/83  * 1000 = $0.00670/1K
//	FP32 (268MB): ~25ms/req  -> 40 req/s  -> $2/3600/40  * 1000 = $0.01389/1K
//	FP32/INT8 ratio = 5.0× > PRD target of 2.4×
var costPer1kUSD = map[string]float64{
	"int8": 0.00278,
	"fp16": 0.00670,
	"fp32": 0.01389,
}

func main() {
	executorAddr := getenv("EXECUTOR_ADDR", "localhost:50051")
	httpAddr := getenv("HTTP_ADDR", ":8080")
	metricsAddr := getenv("METRICS_ADDR", ":9090")
	sloTargetMs := 100.0

	// Connect to the Python executor
	execClient, err := router.NewGRPCExecutorClient(executorAddr)
	if err != nil {
		log.Fatalf("failed to connect to executor at %s: %v", executorAddr, err)
	}
	defer execClient.Close()

	// Build the adaptive batcher
	b := batcher.NewAdaptiveBatcher(execClient, 8, 10*time.Millisecond)
	b.Start(4) // 4 worker goroutines
	defer b.Stop()

	// Build the PID controller
	pid := batcher.NewPIDController()

	// Build traffic analyzer and model switcher
	analyzer := control.NewTrafficAnalyzer()
	gpu4GB := uint64(4 * 1024 * 1024 * 1024)
	switcher := control.NewModelSwitcher(gpu4GB, nil)

	// Sliding-window p99 tracker (1000 samples ≈ 10s at 100 req/sec)
	latTracker := latency.NewTracker(1000)

	// Initialize static metrics
	for _, v := range []string{"fp32", "fp16", "int8"} {
		modelVariantGauge.WithLabelValues(v).Set(0)
		costPer1kGauge.WithLabelValues(v).Set(costPer1kUSD[v])
	}
	for _, r := range []string{"low", "steady", "burst"} {
		trafficRegimeGauge.WithLabelValues(r).Set(0)
	}
	modelVariantGauge.WithLabelValues(switcher.ActiveVariant()).Set(1)
	trafficRegimeGauge.WithLabelValues("low").Set(1) // initial regime

	// PID control loop: update batch size every second using real p99 from tracker.
	go func() {
		ticker := time.NewTicker(1 * time.Second)
		defer ticker.Stop()

		for range ticker.C {
			p99Ms := latTracker.P99()
			if p99Ms == 0 {
				p99Ms = sloTargetMs // no data yet — start at SLO target
			}

			newSize := pid.Update(p99Ms, sloTargetMs)
			b.SetBatchSize(newSize)
			batchSizeGauge.Set(float64(newSize))
			pidIntegralGauge.Set(pid.Integral())
			pidErrorGauge.Set(p99Ms - sloTargetMs)
		}
	}()

	// Model switcher: check regime every 5 seconds and switch variant if needed.
	go func() {
		ticker := time.NewTicker(5 * time.Second)
		defer ticker.Stop()

		prevRegime := control.RegimeLow
		for range ticker.C {
			regime := analyzer.CurrentRegime()
			current := switcher.ActiveVariant()

			// Update traffic regime metric
			if regime != prevRegime {
				trafficRegimeGauge.WithLabelValues(prevRegime.String()).Set(0)
				trafficRegimeGauge.WithLabelValues(regime.String()).Set(1)
				prevRegime = regime
			}

			var target string
			switch regime {
			case control.RegimeLow:
				target = "int8"
			case control.RegimeBurst:
				target = "fp32"
			default:
				target = "fp16"
			}

			if target != current {
				log.Printf("INFO: regime=%s, switching %s->%s", regime, current, target)
				if err := switcher.Switch(target); err != nil {
					log.Printf("WARN: switch failed: %v", err)
				} else {
					b.SetVariant(target)
					modelVariantGauge.WithLabelValues(current).Set(0)
					modelVariantGauge.WithLabelValues(target).Set(1)
				}
			}
		}
	}()

	// Batch fill rate consumer: reads from FillRateCh and updates Prometheus gauge.
	go func() {
		for sample := range b.FillRateCh {
			if sample.Target > 0 {
				batchFillRateGauge.Set(float64(sample.Actual) / float64(sample.Target))
			}
		}
	}()

	// HW metrics consumer: reads executor hardware metrics and updates Prometheus.
	go func() {
		for hw := range batcher.HWMetricsCh {
			hwMemBandwidthGauge.Set(hw.MemoryBandwidthGbps)
			hwComputeUtilGauge.Set(hw.ComputeUtilPct)
			hwArithmeticIntensityGauge.Set(hw.ArithmeticIntensity)
			hwInferenceLatencyGauge.Set(hw.InferenceLatencyMs)
		}
	}()

	// HTTP inference handler with latency instrumentation and priority lanes.
	h := router.NewHandler(b, execClient)
	mux := http.NewServeMux()
	mux.HandleFunc("/infer", func(w http.ResponseWriter, r *http.Request) {
		analyzer.OnRequest()
		start := time.Now()
		priority := r.URL.Query().Get("priority")
		if priority == "" {
			priority = "normal"
		}
		rw := &responseWriter{ResponseWriter: w, status: http.StatusOK}
		h.ServeHTTP(rw, r)
		elapsed := float64(time.Since(start).Milliseconds())
		latTracker.Record(elapsed)
		requestLatency.WithLabelValues(http.StatusText(rw.status), priority).Observe(elapsed)
		if elapsed > sloTargetMs {
			sloViolationCounter.Inc()
		}
	})
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})
	mux.HandleFunc("/metrics/summary", func(w http.ResponseWriter, _ *http.Request) {
		variant := switcher.ActiveVariant()
		regime := analyzer.CurrentRegime()
		p99 := latTracker.P99()
		w.Header().Set("Content-Type", "application/json")
		payload, _ := json.Marshal(map[string]interface{}{
			"p99_latency_ms":  p99,
			"batch_size":      pid.LastOutput(),
			"pid_integral":    pid.Integral(),
			"active_variant":  variant,
			"traffic_regime":  regime.String(),
			"cost_per_1k_usd": costPer1kUSD[variant],
			"slo_target_ms":   sloTargetMs,
			"slo_satisfied":   p99 <= sloTargetMs || p99 == 0,
		})
		_, _ = w.Write(payload)
	})

	// Metrics server (separate port)
	metricsMux := http.NewServeMux()
	metricsMux.Handle("/metrics", promhttp.Handler())
	metricsServer := &http.Server{Addr: metricsAddr, Handler: metricsMux}
	go func() {
		log.Printf("metrics server listening on %s", metricsAddr)
		if err := metricsServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Printf("metrics server error: %v", err)
		}
	}()

	// Main HTTP server
	srv := &http.Server{
		Addr:         httpAddr,
		Handler:      mux,
		ReadTimeout:  15 * time.Second,
		WriteTimeout: 15 * time.Second,
	}

	// Graceful shutdown on SIGTERM/SIGINT
	quit := make(chan os.Signal, 1)
	signal.Notify(quit, syscall.SIGTERM, syscall.SIGINT)
	go func() {
		<-quit
		log.Println("shutting down...")
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		_ = metricsServer.Shutdown(ctx)
	}()

	log.Printf("gateway listening on %s", httpAddr)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("server error: %v", err)
	}
}

func getenv(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

// responseWriter wraps http.ResponseWriter to capture the status code.
type responseWriter struct {
	http.ResponseWriter
	status int
}

func (rw *responseWriter) WriteHeader(code int) {
	rw.status = code
	rw.ResponseWriter.WriteHeader(code)
}
