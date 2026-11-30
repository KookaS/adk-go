// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package triggers_test

import (
	"context"
	"errors"
	"iter"
	"net/http"
	"net/http/httptest"
	"os"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/mux"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest/controllers/triggers"
	"google.golang.org/adk/v2/server/adkrest/internal/fakes"
	"google.golang.org/adk/v2/session"
)

var errThrottled = errors.New("429 ResourceExhausted")

// slotHandler is one trigger surface under test: it builds a controller and
// a request for the named app.
type slotHandler struct {
	name    string
	handler func(loader agent.Loader, cfg triggers.TriggerConfig) http.HandlerFunc
	request func(t *testing.T, app string) *http.Request
}

var slotHandlers = []slotHandler{
	{
		name: "pubsub",
		handler: func(loader agent.Loader, cfg triggers.TriggerConfig) http.HandlerFunc {
			ss := &fakes.FakeSessionService{Sessions: make(map[fakes.SessionKey]fakes.TestSession)}
			return triggers.NewPubSubController(ss, loader, nil, nil, runner.PluginConfig{}, cfg).PubSubTriggerHandler
		},
		request: func(t *testing.T, app string) *http.Request {
			return mux.SetURLVars(buildPubSubRequest(t, "hello"), map[string]string{"app_name": app})
		},
	},
	{
		name: "eventarc",
		handler: func(loader agent.Loader, cfg triggers.TriggerConfig) http.HandlerFunc {
			ss := &fakes.FakeSessionService{Sessions: make(map[fakes.SessionKey]fakes.TestSession)}
			return triggers.NewEventarcController(ss, loader, nil, nil, runner.PluginConfig{}, cfg).EventarcTriggerHandler
		},
		request: func(t *testing.T, app string) *http.Request {
			return mux.SetURLVars(buildEventarcRequest(t, "hello"), map[string]string{"app_name": app})
		},
	},
}

// funcAgent returns an agent named name that calls run once per attempt.
func funcAgent(t *testing.T, name string, run func() error) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{
		Name: name,
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				if err := run(); err != nil {
					yield(nil, err)
					return
				}
				yield(&session.Event{ID: name + "-done"}, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New(%s): %v", name, err)
	}
	return a
}

func multiLoader(t *testing.T, agents ...agent.Agent) agent.Loader {
	t.Helper()
	l, err := agent.NewMultiLoader(agents[0], agents[1:]...)
	if err != nil {
		t.Fatalf("NewMultiLoader: %v", err)
	}
	return l
}

// TestSlotFreeDuringBackoff: one app's delivery is throttled once and sleeps
// its backoff. A delivery for another app arrives during that sleep. With
// MaxConcurrentRuns 1 it should start at once, because the throttled delivery
// is not calling the model while it sleeps.
func TestSlotFreeDuringBackoff(t *testing.T) {
	const backoff = 500 * time.Millisecond // BaseDelay = MaxDelay, so 500 to 750 ms with jitter
	const otherRun = 300 * time.Millisecond
	for _, h := range slotHandlers {
		t.Run(h.name, func(t *testing.T) {
			var attempts atomic.Int32
			firstAttempt := make(chan struct{})
			throttled := funcAgent(t, "throttled-app", func() error {
				if attempts.Add(1) == 1 {
					close(firstAttempt)
					return errThrottled
				}
				return nil
			})
			otherStarted := make(chan time.Time, 1)
			other := funcAgent(t, "other-app", func() error {
				otherStarted <- time.Now()
				time.Sleep(otherRun)
				return nil
			})
			serve := h.handler(multiLoader(t, throttled, other), triggers.TriggerConfig{
				MaxConcurrentRuns: 1, MaxRetries: 3, BaseDelay: backoff, MaxDelay: backoff,
			})

			var wg sync.WaitGroup
			var aTotal time.Duration
			aStart := time.Now()
			wg.Go(func() {
				serve(httptest.NewRecorder(), h.request(t, "throttled-app"))
				aTotal = time.Since(aStart)
			})
			<-firstAttempt
			bArrived := time.Now()
			wg.Go(func() { serve(httptest.NewRecorder(), h.request(t, "other-app")) })
			waited := (<-otherStarted).Sub(bArrived)
			wg.Wait()

			t.Logf("other-app waited %v for a slot, throttled-app total %v",
				waited.Round(time.Millisecond), aTotal.Round(time.Millisecond))
			if waited > 100*time.Millisecond {
				t.Errorf("other-app waited %v for a slot held by a delivery sleeping its backoff, want under 100ms",
					waited.Round(time.Millisecond))
			}
		})
	}
}

// TestQueuedDeliveryHonorsCancel: a delivery waiting for a slot whose request
// is canceled (the push client gave up) should return, not wait for the slot
// and then run the agent for nobody.
func TestQueuedDeliveryHonorsCancel(t *testing.T) {
	for _, h := range slotHandlers {
		t.Run(h.name, func(t *testing.T) {
			holderStarted := make(chan struct{})
			release := make(chan struct{})
			holder := funcAgent(t, "holder-app", func() error {
				close(holderStarted)
				<-release
				return nil
			})
			var queuedRan atomic.Bool
			queued := funcAgent(t, "queued-app", func() error {
				queuedRan.Store(true)
				return nil
			})
			serve := h.handler(multiLoader(t, holder, queued), triggers.TriggerConfig{
				MaxConcurrentRuns: 1, MaxRetries: 3, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond,
			})

			var wg sync.WaitGroup
			wg.Go(func() { serve(httptest.NewRecorder(), h.request(t, "holder-app")) })
			<-holderStarted

			// Derive from the request's own context: mux keeps the app name there.
			req := h.request(t, "queued-app")
			ctx, cancel := context.WithCancel(req.Context())
			returned := make(chan struct{})
			rr := httptest.NewRecorder()
			wg.Go(func() {
				serve(rr, req.WithContext(ctx))
				close(returned)
			})
			time.Sleep(50 * time.Millisecond)
			cancel()

			returnedBeforeRelease := false
			select {
			case <-returned:
				returnedBeforeRelease = true
			case <-time.After(500 * time.Millisecond):
			}
			close(release)
			wg.Wait()

			t.Logf("returned within 500ms of cancel: %v, queued agent ran: %v, status %d",
				returnedBeforeRelease, queuedRan.Load(), rr.Code)
			if !returnedBeforeRelease {
				t.Error("a canceled delivery kept waiting for a slot")
			}
			if queuedRan.Load() {
				t.Error("the agent ran for a delivery whose request was already canceled")
			}
		})
	}
}

// TestSlotHeldDefaults measures the wait with the launcher's defaults (3
// retries, 1s base delay, 10s max delay) when one delivery is throttled on
// every attempt. Slow, so it runs only with ADK_SLOT_DEFAULTS=1.
func TestSlotHeldDefaults(t *testing.T) {
	if os.Getenv("ADK_SLOT_DEFAULTS") == "" {
		t.Skip("set ADK_SLOT_DEFAULTS=1 to run")
	}
	h := slotHandlers[0]
	firstAttempt := make(chan struct{})
	var once sync.Once
	throttled := funcAgent(t, "throttled-app", func() error {
		once.Do(func() { close(firstAttempt) })
		return errThrottled
	})
	otherStarted := make(chan time.Time, 1)
	other := funcAgent(t, "other-app", func() error {
		otherStarted <- time.Now()
		return nil
	})
	serve := h.handler(multiLoader(t, throttled, other), triggers.TriggerConfig{
		MaxConcurrentRuns: 1, MaxRetries: 3, BaseDelay: time.Second, MaxDelay: 10 * time.Second,
	})
	var wg sync.WaitGroup
	wg.Go(func() { serve(httptest.NewRecorder(), h.request(t, "throttled-app")) })
	<-firstAttempt
	bArrived := time.Now()
	wg.Go(func() { serve(httptest.NewRecorder(), h.request(t, "other-app")) })
	waited := (<-otherStarted).Sub(bArrived)
	wg.Wait()
	t.Logf("defaults: other-app waited %v for a slot", waited.Round(time.Millisecond))
}

// TestThrottledBurst: every delivery is throttled on every attempt. Reports
// how long the burst takes and the most attempts in flight at once, which
// must never exceed MaxConcurrentRuns. Freeing the slot during backoff packs
// the same attempts into less time.
func TestThrottledBurst(t *testing.T) {
	const (
		limit      = 2
		deliveries = 6
		backoff    = 200 * time.Millisecond
	)
	var inFlight, maxInFlight, attempts atomic.Int32
	throttled := funcAgent(t, "throttled-app", func() error {
		n := inFlight.Add(1)
		for {
			m := maxInFlight.Load()
			if n <= m || maxInFlight.CompareAndSwap(m, n) {
				break
			}
		}
		attempts.Add(1)
		time.Sleep(20 * time.Millisecond) // the model call that gets a 429
		inFlight.Add(-1)
		return errThrottled
	})
	h := slotHandlers[0]
	serve := h.handler(agent.NewSingleLoader(throttled), triggers.TriggerConfig{
		MaxConcurrentRuns: limit, MaxRetries: 3, BaseDelay: backoff, MaxDelay: backoff,
	})
	start := time.Now()
	var wg sync.WaitGroup
	for range deliveries {
		wg.Go(func() { serve(httptest.NewRecorder(), h.request(t, "throttled-app")) })
	}
	wg.Wait()
	elapsed := time.Since(start)
	t.Logf("burst of %d: %v, %d attempts, max in flight %d (limit %d)",
		deliveries, elapsed.Round(time.Millisecond), attempts.Load(), maxInFlight.Load(), limit)
	if got := maxInFlight.Load(); got > limit {
		t.Errorf("max attempts in flight = %d, want <= %d", got, limit)
	}
}

// TestRetryWaitsBehindNewcomer: the cost of freeing the slot during backoff.
// A delivery for another app takes the slot while the throttled one sleeps,
// and runs longer than the backoff, so the throttled delivery's retry waits
// for it. Reports both finish times.
func TestRetryWaitsBehindNewcomer(t *testing.T) {
	const backoff = 500 * time.Millisecond
	const otherRun = time.Second
	h := slotHandlers[0]
	var attempts atomic.Int32
	firstAttempt := make(chan struct{})
	throttled := funcAgent(t, "throttled-app", func() error {
		if attempts.Add(1) == 1 {
			close(firstAttempt)
			return errThrottled
		}
		return nil
	})
	other := funcAgent(t, "other-app", func() error {
		time.Sleep(otherRun)
		return nil
	})
	serve := h.handler(multiLoader(t, throttled, other), triggers.TriggerConfig{
		MaxConcurrentRuns: 1, MaxRetries: 3, BaseDelay: backoff, MaxDelay: backoff,
	})
	start := time.Now()
	var wg sync.WaitGroup
	var aDone, bDone time.Duration
	wg.Go(func() {
		serve(httptest.NewRecorder(), h.request(t, "throttled-app"))
		aDone = time.Since(start)
	})
	<-firstAttempt
	wg.Go(func() {
		serve(httptest.NewRecorder(), h.request(t, "other-app"))
		bDone = time.Since(start)
	})
	wg.Wait()
	t.Logf("throttled-app done at %v, other-app done at %v",
		aDone.Round(time.Millisecond), bDone.Round(time.Millisecond))
}

// TestNegativeRetriesFreesSlot: a slot taken before the retry loop must be
// freed even when the loop never runs (MaxRetries below 0), or the next
// delivery blocks forever.
func TestNegativeRetriesFreesSlot(t *testing.T) {
	for _, h := range slotHandlers {
		t.Run(h.name, func(t *testing.T) {
			a := funcAgent(t, "test-agent", func() error { return nil })
			serve := h.handler(agent.NewSingleLoader(a), triggers.TriggerConfig{
				MaxConcurrentRuns: 1, MaxRetries: -1, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond,
			})
			done := make(chan struct{})
			go func() {
				serve(httptest.NewRecorder(), h.request(t, "test-agent"))
				serve(httptest.NewRecorder(), h.request(t, "test-agent"))
				close(done)
			}()
			select {
			case <-done:
			case <-time.After(2 * time.Second):
				t.Fatal("the second delivery is still waiting for the only slot")
			}
		})
	}
}
