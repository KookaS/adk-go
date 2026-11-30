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
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest/controllers/triggers"
	"google.golang.org/adk/v2/server/adkrest/internal/fakes"
)

// TestMaxRetriesNeverAcksAnUnprocessedMessage pins the contract both trigger
// handlers owe Pub/Sub and Eventarc: a 200 acknowledges the message, so it may
// only follow a run that succeeded. Anything else must be a 5xx, which makes
// the upstream service redeliver. The negative rows leave open whether a fix
// runs the agent once or refuses the message, since either keeps the message.
func TestMaxRetriesNeverAcksAnUnprocessedMessage(t *testing.T) {
	throttled := func(n int) []error {
		errs := make([]error, n)
		for i := range errs {
			errs[i] = fmt.Errorf("429 ResourceExhausted")
		}
		return errs
	}
	tests := []struct {
		name       string
		maxRetries int
		results    []error
		wantCode   int // 0: 200 with at least one run, or a 5xx
		wantRuns   int // -1: not checked
	}{
		{name: "negative/succeeds", maxRetries: -1, wantRuns: -1},
		{name: "negative/throttled", maxRetries: -1, results: throttled(10), wantCode: http.StatusInternalServerError, wantRuns: -1},
		{name: "negative/fails", maxRetries: -1, results: []error{fmt.Errorf("boom")}, wantCode: http.StatusInternalServerError, wantRuns: -1},
		{name: "zero/succeeds", maxRetries: 0, wantCode: http.StatusOK, wantRuns: 1},
		{name: "zero/throttled", maxRetries: 0, results: throttled(10), wantCode: http.StatusInternalServerError, wantRuns: 1},
		{name: "three/throttled_once", maxRetries: 3, results: throttled(1), wantCode: http.StatusOK, wantRuns: 2},
		{name: "three/throttled_always", maxRetries: 3, results: throttled(10), wantCode: http.StatusInternalServerError, wantRuns: 4},
	}
	for _, tc := range tests {
		for _, kind := range []string{"pubsub", "eventarc"} {
			t.Run(kind+"/"+tc.name, func(t *testing.T) {
				runs := 0
				a := createMockAgent(t, tc.results, &runs, nil)
				cfg := triggers.TriggerConfig{
					MaxRetries:        tc.maxRetries,
					BaseDelay:         time.Millisecond,
					MaxDelay:          5 * time.Millisecond,
					MaxConcurrentRuns: 1,
				}
				ss := &fakes.FakeSessionService{Sessions: make(map[fakes.SessionKey]fakes.TestSession)}
				rr := httptest.NewRecorder()
				if kind == "pubsub" {
					triggers.NewPubSubController(ss, agent.NewSingleLoader(a), nil, nil, runner.PluginConfig{}, cfg).
						PubSubTriggerHandler(rr, buildPubSubRequest(t, "hello"))
				} else {
					triggers.NewEventarcController(ss, agent.NewSingleLoader(a), nil, nil, runner.PluginConfig{}, cfg).
						EventarcTriggerHandler(rr, buildEventarcRequest(t, "hello"))
				}
				t.Logf("MaxRetries=%d: agent runs=%d, HTTP %d", tc.maxRetries, runs, rr.Code)
				if rr.Code == http.StatusOK && runs == 0 {
					t.Errorf("HTTP 200 with no agent run: the message is acknowledged and lost")
				}
				if tc.wantCode == 0 && rr.Code != http.StatusOK && rr.Code < 500 {
					t.Errorf("got HTTP %d, want 200 or a 5xx", rr.Code)
				}
				if tc.wantCode != 0 && rr.Code != tc.wantCode {
					t.Errorf("got HTTP %d, want %d", rr.Code, tc.wantCode)
				}
				if tc.wantRuns >= 0 && runs != tc.wantRuns {
					t.Errorf("got %d agent runs, want %d", runs, tc.wantRuns)
				}
			})
		}
	}
}
