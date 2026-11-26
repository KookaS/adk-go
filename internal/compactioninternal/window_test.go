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

package compactioninternal

import (
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

func TestLongestSelfContainedPrefix(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		events []*session.Event
		want   []string // event IDs of the returned prefix
	}{
		{
			name:   "empty",
			events: nil,
			want:   nil,
		},
		{
			name:   "plain text events are all self contained",
			events: []*session.Event{textEvent("a", "inv1", 1, "hi"), textEvent("b", "inv1", 2, "hello")},
			want:   []string{"a", "b"},
		},
		{
			name: "call and response in range",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "hi"),
				callEvent("b", "inv1", 2, "c1"),
				responseEvent("c", "inv1", 3, "c1"),
			},
			want: []string{"a", "b", "c"},
		},
		{
			name: "dangling call truncates the prefix",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "hi"),
				callEvent("b", "inv1", 2, "c1"),
			},
			want: []string{"a"},
		},
		{
			name: "trailing events after a dangling call are also dropped",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "hi"),
				callEvent("b", "inv1", 2, "c1"),
				textEvent("c", "inv1", 3, "still thinking"),
			},
			want: []string{"a"},
		},
		{
			name: "parallel calls need every response",
			events: []*session.Event{
				multiCallEvent("a", "inv1", 1, "c1", "c2"),
				responseEvent("b", "inv1", 2, "c1"),
				responseEvent("c", "inv1", 3, "c2"),
			},
			want: []string{"a", "b", "c"},
		},
		{
			name: "parallel calls missing one response",
			events: []*session.Event{
				textEvent("z", "inv1", 1, "hi"),
				multiCallEvent("a", "inv1", 2, "c1", "c2"),
				responseEvent("b", "inv1", 3, "c1"),
			},
			want: []string{"z"},
		},
		{
			name: "unresolved tool confirmation blocks the prefix",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "hi"),
				confirmationEvent("b", "inv1", 2, "c1"),
			},
			want: []string{"a"},
		},
		{
			name: "resolved tool confirmation is fine",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "hi"),
				confirmationEvent("b", "inv1", 2, "c1"),
				responseEvent("c", "inv1", 3, "c1"),
			},
			want: []string{"a", "b", "c"},
		},
		{
			// The request rides on the tool's own response, which must not
			// close the call the request is about.
			name: "unresolved credential request blocks the prefix",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "hi"),
				callEvent("b", "inv1", 2, "c1"),
				withAuthRequest(responseEvent("c", "inv1", 3, "c1"), "c1"),
			},
			want: []string{"a"},
		},
		{
			name: "credential request resolved by the rerun is fine",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "hi"),
				callEvent("b", "inv1", 2, "c1"),
				withAuthRequest(responseEvent("c", "inv1", 3, "c1"), "c1"),
				responseEvent("d", "inv1", 4, "c1"),
			},
			want: []string{"a", "b", "c", "d"},
		},
		{
			name: "response within the same event as its call still opens the obligation",
			events: []*session.Event{
				callAndResponseEvent("a", "inv1", 1, "c1"),
			},
			// Responses are applied before calls within an event, so the call
			// in this same event is still open at the end of it.
			want: nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := ids(longestSelfContainedPrefix(tc.events))
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("longestSelfContainedPrefix() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestSelectSlidingWindow(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		events   []*session.Event
		interval int
		overlap  int
		want     []string
	}{
		{
			name:     "interval not reached",
			events:   []*session.Event{textEvent("a", "inv1", 1, "hi"), textEvent("b", "inv1", 2, "hello")},
			interval: 2,
			want:     nil,
		},
		{
			name: "first compaction covers both invocations",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"), textEvent("b", "inv1", 2, "a1"),
				textEvent("c", "inv2", 3, "q2"), textEvent("d", "inv2", 4, "a2"),
			},
			interval: 2,
			want:     []string{"a", "b", "c", "d"},
		},
		{
			name: "interval zero disables selection",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"), textEvent("b", "inv2", 2, "q2"),
			},
			interval: 0,
			want:     nil,
		},
		{
			name: "only one new invocation since the last compaction",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"), textEvent("b", "inv1", 2, "a1"),
				textEvent("c", "inv2", 3, "q2"), textEvent("d", "inv2", 4, "a2"),
				compactionEvent("s1", 5, 1, 4, "summary of 1-2"),
				textEvent("e", "inv3", 6, "q3"), textEvent("f", "inv3", 7, "a3"),
			},
			interval: 2,
			overlap:  1,
			want:     nil,
		},
		{
			name: "second compaction pulls one invocation back via overlap",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"), textEvent("b", "inv1", 2, "a1"),
				textEvent("c", "inv2", 3, "q2"), textEvent("d", "inv2", 4, "a2"),
				compactionEvent("s1", 5, 1, 4, "summary of 1-2"),
				textEvent("e", "inv3", 6, "q3"), textEvent("f", "inv3", 7, "a3"),
				textEvent("g", "inv4", 8, "q4"), textEvent("h", "inv4", 9, "a4"),
			},
			interval: 2,
			overlap:  1,
			want:     []string{"c", "d", "e", "f", "g", "h"},
		},
		{
			name: "zero overlap starts after the previous compaction",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"), textEvent("b", "inv1", 2, "a1"),
				textEvent("c", "inv2", 3, "q2"), textEvent("d", "inv2", 4, "a2"),
				compactionEvent("s1", 5, 1, 4, "summary of 1-2"),
				textEvent("e", "inv3", 6, "q3"), textEvent("f", "inv3", 7, "a3"),
				textEvent("g", "inv4", 8, "q4"), textEvent("h", "inv4", 9, "a4"),
			},
			interval: 2,
			overlap:  0,
			want:     []string{"e", "f", "g", "h"},
		},
		{
			name: "window is trimmed so an open call is never summarized alone",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"), textEvent("b", "inv1", 2, "a1"),
				textEvent("c", "inv2", 3, "q2"), callEvent("d", "inv2", 4, "c1"),
			},
			interval: 2,
			want:     []string{"a", "b", "c"},
		},
		{
			name: "nil when the whole window is one open call",
			events: []*session.Event{
				callEvent("a", "inv1", 1, "c1"),
				callEvent("b", "inv2", 2, "c2"),
			},
			interval: 2,
			want:     nil,
		},
		{
			name: "events without an invocation ID are ignored",
			events: []*session.Event{
				textEvent("a", "", 1, "orphan"),
				textEvent("b", "inv1", 2, "q1"),
				textEvent("c", "inv2", 3, "q2"),
			},
			interval: 2,
			want:     []string{"b", "c"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := ids(selectSlidingWindow(tc.events, tc.interval, tc.overlap))
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("selectSlidingWindow(interval=%d, overlap=%d) mismatch (-want +got):\n%s", tc.interval, tc.overlap, diff)
			}
		})
	}
}

func TestLatestCompactionEvent(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		events []*session.Event
		want   string // event ID, "" for nil
	}{
		{
			name:   "no compactions",
			events: []*session.Event{textEvent("a", "inv1", 1, "hi")},
			want:   "",
		},
		{
			name:   "single compaction",
			events: []*session.Event{compactionEvent("s1", 5, 1, 4, "sum")},
			want:   "s1",
		},
		{
			name: "wider compaction wins over the narrower one it contains",
			events: []*session.Event{
				compactionEvent("s1", 5, 1, 4, "narrow"),
				compactionEvent("s2", 9, 1, 8, "wide"),
			},
			want: "s2",
		},
		{
			// Both survive, and the later one is the seed.
			//
			// An earlier record cannot subsume a later one however much wider
			// its range looks, because a summary never covers an event recorded
			// after it: the events between the two are inside the wide range
			// and covered only by the narrow record. Discarding the narrow one
			// on a timestamp comparison alone put those events back in the
			// prompt raw, and left them uncompactable for good, because window
			// selection counted the discarded record as covering them while
			// assembly did not.
			name: "a later narrower compaction survives an earlier wider one",
			events: []*session.Event{
				compactionEvent("s1", 9, 1, 8, "wide"),
				compactionEvent("s2", 10, 3, 6, "narrow"),
			},
			want: "s2",
		},
		{
			name: "identical ranges keep the later event",
			events: []*session.Event{
				compactionEvent("s1", 5, 1, 4, "first"),
				compactionEvent("s2", 6, 1, 4, "second"),
			},
			want: "s2",
		},
		{
			name: "partially overlapping compactions both survive, latest wins",
			events: []*session.Event{
				compactionEvent("s1", 5, 1, 4, "left"),
				compactionEvent("s2", 9, 3, 8, "right"),
			},
			want: "s2",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := LatestCompactionEvent(tc.events)
			gotID := ""
			if got != nil {
				gotID = got.ID
			}
			if gotID != tc.want {
				t.Errorf("LatestCompactionEvent() = %q, want %q", gotID, tc.want)
			}
		})
	}
}

func TestConfigValidate(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		cfg     *compaction.Config
		wantErr bool
	}{
		{name: "nil is valid", cfg: nil},
		// nil means "disabled"; an allocated-but-empty config means the
		// caller intended something and configured nothing.
		{name: "empty but non-nil is a mistake", cfg: &compaction.Config{}, wantErr: true},
		{name: "sliding window", cfg: &compaction.Config{CompactionInterval: 3, OverlapSize: 1}},
		{name: "sliding window with zero overlap", cfg: &compaction.Config{CompactionInterval: 3}},
		{name: "tail retention", cfg: &compaction.Config{TokenThreshold: 1000, EventRetentionSize: 5}},
		{name: "both strategies", cfg: &compaction.Config{CompactionInterval: 3, OverlapSize: 1, TokenThreshold: 1000, EventRetentionSize: 5}},
		{name: "negative interval", cfg: &compaction.Config{CompactionInterval: -1}, wantErr: true},
		{name: "negative overlap", cfg: &compaction.Config{CompactionInterval: 1, OverlapSize: -1}, wantErr: true},
		{name: "negative token threshold", cfg: &compaction.Config{TokenThreshold: -1}, wantErr: true},
		{name: "negative retention size", cfg: &compaction.Config{TokenThreshold: 1, EventRetentionSize: -1}, wantErr: true},
		{name: "overlap without interval", cfg: &compaction.Config{OverlapSize: 2, TokenThreshold: 10}, wantErr: true},
		{name: "retention without threshold", cfg: &compaction.Config{EventRetentionSize: 2, CompactionInterval: 1}, wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			err := tc.cfg.Validate()
			if gotErr := err != nil; gotErr != tc.wantErr {
				t.Errorf("Validate() error = %v, wantErr %t", err, tc.wantErr)
			}
		})
	}
}

func TestHasSlidingWindow(t *testing.T) {
	t.Parallel()

	var nilCfg *compaction.Config
	if HasSlidingWindow(nilCfg) {
		t.Error("a nil Config must report sliding window disabled")
	}
	if !HasSlidingWindow(&compaction.Config{CompactionInterval: 2}) {
		t.Error("HasSlidingWindow() = false, want true when CompactionInterval > 0")
	}
	if HasSlidingWindow(&compaction.Config{TokenThreshold: 10}) {
		t.Error("HasSlidingWindow() = true, want false when CompactionInterval is 0")
	}
}

func TestHasTailRetention(t *testing.T) {
	t.Parallel()

	var nilCfg *compaction.Config
	if HasTailRetention(nilCfg) {
		t.Error("a nil Config must report tail retention disabled")
	}
	if !HasTailRetention(&compaction.Config{TokenThreshold: 10}) {
		t.Error("HasTailRetention() = false, want true when TokenThreshold > 0")
	}
	if HasTailRetention(&compaction.Config{CompactionInterval: 2}) {
		t.Error("HasTailRetention() = true, want false when TokenThreshold is 0")
	}
}

func TestHasUsableSummary(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		event *session.Event
		want  bool
	}{
		{name: "nil", event: nil, want: false},
		{name: "plain event", event: textEvent("a", "inv1", 1, "hi"), want: false},
		{name: "compaction", event: compactionEvent("s1", 5, 1, 4, "sum"), want: true},
		{
			name: "compaction with no content is not usable",
			event: &session.Event{
				ID:      "s1",
				Actions: session.EventActions{Compaction: &session.EventCompaction{StartTimestamp: at(1), EndTimestamp: at(4)}},
			},
			want: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := HasUsableSummary(tc.event); got != tc.want {
				t.Errorf("HasUsableSummary() = %t, want %t", got, tc.want)
			}
		})
	}
}

func TestConfirmationEventOpensObligation(t *testing.T) {
	t.Parallel()

	// Guard against the helper silently producing an event with no
	// confirmation, which would make TestLongestSelfContainedPrefix vacuous.
	ev := confirmationEvent("b", "inv1", 2, "c1")
	if _, ok := ev.Actions.RequestedToolConfirmations["c1"]; !ok {
		t.Fatalf("confirmationEvent() produced no RequestedToolConfirmations entry, got %v", ev.Actions.RequestedToolConfirmations)
	}
	if _, ok := any(ev.Actions.RequestedToolConfirmations["c1"]).(toolconfirmation.ToolConfirmation); !ok {
		t.Fatal("RequestedToolConfirmations entry has an unexpected type")
	}
}

// assertWindowCoversItsRange checks the invariant the interval model depends
// on: the set of events a summary covers must equal the set it summarized.
//
// Coverage is recorded as an inclusive timestamp range and the prompt builder
// drops everything inside it, so any event that falls in the range but is
// missing from the window would be dropped without ever being summarized.
func assertWindowCoversItsRange(t *testing.T, all, window []*session.Event) {
	t.Helper()
	if len(window) == 0 {
		return
	}
	start, end := window[0].Timestamp, window[len(window)-1].Timestamp
	inWindow := make(map[*session.Event]bool, len(window))
	for _, ev := range window {
		inWindow[ev] = true
	}
	for _, ev := range all {
		if hasCompaction(ev) || inWindow[ev] {
			continue
		}
		if !ev.Timestamp.Before(start) && !ev.Timestamp.After(end) {
			t.Errorf("event %q at %v lies inside the summarized range [%v, %v] but was not summarized, so it would vanish from the prompt",
				ev.ID, ev.Timestamp, start, end)
		}
	}
}

func TestSelectSlidingWindowCoversEverythingInItsRange(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		events []*session.Event
	}{
		{
			name: "event with no invocation ID sits between two invocations",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 2, "a1"),
				// Appended directly to the session rather than by an
				// invocation, so it carries no invocation ID.
				textEvent("orphan", "", 3, "side note"),
				textEvent("c", "inv2", 4, "q2"), modelTextEvent("d", "inv2", 5, "a2"),
			},
		},
		{
			name: "several ID-less events interleaved",
			events: []*session.Event{
				textEvent("x", "", 1, "before"),
				textEvent("a", "inv1", 2, "q1"),
				textEvent("y", "", 3, "middle"),
				modelTextEvent("b", "inv1", 4, "a1"),
				textEvent("c", "inv2", 5, "q2"),
				textEvent("z", "", 6, "later"),
				modelTextEvent("d", "inv2", 7, "a2"),
			},
		},
		{
			name: "trim boundary lands on a timestamp tie",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"),
				modelTextEvent("b", "inv1", 2, "a1"),
				textEvent("c", "inv2", 3, "q2"),
				// These three share a timestamp, and the open call forces a
				// trim right in the middle of the group.
				modelTextEvent("d", "inv2", 4, "a2"),
				callEvent("e", "inv2", 4, "c1"),
				modelTextEvent("f", "inv2", 4, "trailing"),
			},
		},
		{
			name: "overlap reaches back across an ID-less event",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"),
				textEvent("orphan", "", 2, "side note"),
				textEvent("b", "inv2", 3, "q2"),
				compactionEvent("s1", 4, 1, 3, "earlier summary"),
				textEvent("c", "inv3", 5, "q3"),
				textEvent("d", "inv4", 6, "q4"),
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			for _, overlap := range []int{0, 1, 2} {
				window := selectSlidingWindow(tc.events, 2, overlap)
				// assertWindowCoversItsRange has nothing to say about an empty
				// window, so without this the package's central invariant test
				// passes against a selectSlidingWindow that returns nil for
				// everything -- which is exactly how that function is known to
				// fail. Every case here holds two complete invocations at an
				// interval of 2, so a window is owed.
				if len(window) == 0 {
					t.Errorf("selectSlidingWindow(overlap=%d) = empty, want a window over two complete invocations", overlap)
				}
				assertWindowCoversItsRange(t, tc.events, window)
			}
		})
	}
}

// TestSelectSlidingWindowIncludesIDlessEvents pins the specific behavior the
// invariant depends on, so a future refactor that starts filtering again fails
// loudly rather than silently dropping events.
func TestSelectSlidingWindowIncludesIDlessEvents(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 2, "a1"),
		textEvent("orphan", "", 3, "side note"),
		textEvent("c", "inv2", 4, "q2"), modelTextEvent("d", "inv2", 5, "a2"),
	}

	got := ids(selectSlidingWindow(events, 2, 0))
	if diff := cmp.Diff([]string{"a", "b", "orphan", "c", "d"}, got); diff != "" {
		t.Errorf("selectSlidingWindow() mismatch (-want +got):\n%s", diff)
	}
}

// TestSelectSlidingWindowSurvivesBlockedHead pins that a tool call which never
// gets a response does not stop compaction for the rest of the session.
//
// The window is anchored to the last compaction boundary, so an unanswered call
// at the head stays at the head forever. Returning nil there would silently
// disable compaction on exactly the long tool-using sessions that need it.
func TestSelectSlidingWindowSurvivesBlockedHead(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		// interval is chosen per case so the window cap covers every
		// invocation the case sets up. The subject here is the blocked head,
		// not the cap.
		interval int
		events   []*session.Event
		want     []string
	}{
		{
			name:     "unanswered call at the head is stepped over",
			interval: 3,
			events: []*session.Event{
				// inv1 asks a tool something that never answers.
				callEvent("stuck", "inv1", 1, "c1"),
				textEvent("a", "inv2", 2, "q2"), modelTextEvent("b", "inv2", 3, "a2"),
				textEvent("c", "inv3", 4, "q3"), modelTextEvent("d", "inv3", 5, "a3"),
			},
			want: []string{"a", "b", "c", "d"},
		},
		{
			name:     "unanswered confirmation at the head is stepped over",
			interval: 3,
			events: []*session.Event{
				confirmationEvent("stuck", "inv1", 1, "c1"),
				textEvent("a", "inv2", 2, "q2"),
				textEvent("b", "inv3", 3, "q3"),
			},
			want: []string{"a", "b"},
		},
		{
			name:     "unanswered credential request at the head is stepped over",
			interval: 3,
			events: []*session.Event{
				withAuthRequest(newEvent("stuck", "inv1", 1, "model"), "c1"),
				textEvent("a", "inv2", 2, "q2"),
				textEvent("b", "inv3", 3, "q3"),
			},
			want: []string{"a", "b"},
		},
		{
			// c0 never answers, so only stepping over the head can compact
			// here, and the rerun that answers c1 must stay with its request.
			name:     "a tail answering a credential request left in the head is refused",
			interval: 3,
			events: []*session.Event{
				multiCallEvent("calls", "inv1", 1, "c0", "c1"),
				withAuthRequest(responseEvent("ask", "inv1", 2, "c1"), "c1"),
				textEvent("a", "inv2", 3, "q2"),
				responseEvent("rerun", "inv2", 4, "c1"),
				textEvent("b", "inv3", 5, "q3"),
			},
			want: []string{"b"},
		},
		{
			name: "still nil when nothing after the blockage is self-contained",
			events: []*session.Event{
				callEvent("stuck1", "inv1", 1, "c1"),
				callEvent("stuck2", "inv2", 2, "c2"),
			},
			want: nil,
		},
		{
			name: "a resolvable call is trimmed normally, not stepped over",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"),
				modelTextEvent("b", "inv1", 2, "a1"),
				textEvent("c", "inv2", 3, "q2"),
				callEvent("pending", "inv2", 4, "c1"),
			},
			want: []string{"a", "b", "c"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			interval := tc.interval
			if interval == 0 {
				interval = 2
			}
			window := selectSlidingWindow(tc.events, interval, 0)
			if diff := cmp.Diff(tc.want, ids(window)); diff != "" {
				t.Errorf("selectSlidingWindow() mismatch (-want +got):\n%s", diff)
			}
			// Stepping past a blockage must not break the coverage invariant.
			assertWindowCoversItsRange(t, tc.events, window)
		})
	}
}

// TestLongestSelfContainedPrefixIDlessCall pins that a call with no ID is
// treated as an obligation. Pairing is keyed on the ID, which is optional, so
// keying an ID-less call on "" would let the trim that protects every other
// call silently not fire and split it from its response.
func TestLongestSelfContainedPrefixIDlessCall(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		newEvent("idless", "inv1", 2, "model", &genai.Part{
			FunctionCall: &genai.FunctionCall{Name: "tool_without_id"},
		}),
		responseEvent("resp", "inv1", 3, ""),
		modelTextEvent("d", "inv1", 4, "done"),
	}

	// The call must block the prefix rather than sail through it.
	if diff := cmp.Diff([]string{"a"}, ids(longestSelfContainedPrefix(events))); diff != "" {
		t.Errorf("longestSelfContainedPrefix() mismatch (-want +got):\n%s", diff)
	}
}

// TestSelectSlidingWindowIsBoundedByInterval pins that the window covers at
// most interval new invocations rather than running to the end of the session.
//
// Without the cap the window is O(session): enabling compaction on an existing
// deployment would hand a whole live conversation to a single model call.
func TestSelectSlidingWindowIsBoundedByInterval(t *testing.T) {
	t.Parallel()

	// Ten invocations of one turn each, no prior compaction: the entire
	// backlog is new.
	var events []*session.Event
	for i := range 10 {
		events = append(events, textEvent(fmt.Sprintf("q%d", i), fmt.Sprintf("inv%d", i), i+1, "q"))
	}

	window := selectSlidingWindow(events, 3, 0)
	if diff := cmp.Diff([]string{"q0", "q1", "q2"}, ids(window)); diff != "" {
		t.Errorf("selectSlidingWindow() mismatch (-want +got):\n%s\nthe window must not run to the end of the session", diff)
	}
}

// TestSelectSlidingWindowRetryDoesNotGrow pins that a failed attempt comes back
// to a window of the same size rather than a larger one.
//
// A summarizer error records no compaction, so the next turn recomputes from
// the same start. If the window grew with the session, a transient failure
// would leave a window that is more likely to fail again, and the session would
// never recover.
func TestSelectSlidingWindowRetryDoesNotGrow(t *testing.T) {
	t.Parallel()

	var events []*session.Event
	for i := range 3 {
		events = append(events, textEvent(fmt.Sprintf("q%d", i), fmt.Sprintf("inv%d", i), i+1, "q"))
	}
	first := selectSlidingWindow(events, 2, 0)

	// The attempt failed, so nothing was recorded. Two more turns arrive.
	for i := 3; i < 5; i++ {
		events = append(events, textEvent(fmt.Sprintf("q%d", i), fmt.Sprintf("inv%d", i), i+1, "q"))
	}
	retry := selectSlidingWindow(events, 2, 0)

	if len(retry) != len(first) {
		t.Errorf("retry window has %d events, want the same %d as the attempt that failed: %v then %v",
			len(retry), len(first), ids(first), ids(retry))
	}
	if diff := cmp.Diff(ids(first), ids(retry)); diff != "" {
		t.Errorf("retry window mismatch (-first +retry):\n%s", diff)
	}
}

// TestSlidingWindowMakesProgressAcrossABranchChange pins that a branch change
// inside an invocation does not stall compaction.
//
// A window covers one branch and one isolation scope, so when the branch
// changes inside an invocation one summary does not cover all of it. Progress
// was once measured against the newest compaction's end timestamp, and the
// slice was taken from the invocation's first event however much of it was
// already summarized, so every later turn recomputed a byte-identical window
// and paid for a model call that changed nothing.
// Forking a child branch inside one invocation is the ordinary multi-agent
// shape, so this was not an edge case.
func TestSlidingWindowMakesProgressAcrossABranchChange(t *testing.T) {
	t.Parallel()

	branched := func(id, inv string, ts int, branch, text string) *session.Event {
		ev := textEvent(id, inv, ts, text)
		ev.Branch = branch
		return ev
	}
	all := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		modelTextEvent("b", "inv1", 2, "a1"),
		// The branch forks partway through inv2, so the cut lands inside it.
		textEvent("c", "inv2", 3, "q2"),
		branched("d", "inv2", 4, "child", "sub-agent work"),
		branched("e", "inv2", 5, "child", "more sub-agent work"),
	}

	var chosen [][]string
	for pass := 1; pass <= 4; pass++ {
		w := selectSlidingWindow(all, 1, 0)
		if len(w) == 0 {
			break
		}
		chosen = append(chosen, ids(w))

		summary, err := newSummaryEvent(w, w, genai.NewContentFromText("summary", "model"), nil)
		if err != nil {
			t.Fatalf("pass %d: newSummaryEvent() error = %v", pass, err)
		}
		summary.ID = fmt.Sprintf("s%d", pass)
		summary.InvocationID = fmt.Sprintf("e-compaction-%d", pass)
		summary.Timestamp = at(10 + pass)
		all = append(all, summary)
	}

	// Every pass moves on, and the session runs out of things to summarize
	// rather than re-offering the same slice for ever.
	want := [][]string{{"a", "b"}, {"c"}, {"d", "e"}}
	if diff := cmp.Diff(want, chosen); diff != "" {
		t.Errorf("windows chosen across passes mismatch (-want +got):\n%s", diff)
	}
}

// TestSlidingWindowRecoversFromABlockedInvocation pins that the window keeps
// advancing when an invocation stays partly uncompacted.
//
// endID resolved from firstNew, and firstNew does not move while nothing is
// compacted, so once endID's invocation was fully covered the slice bounds
// inverted and selection returned nil on every later turn. Silently, since an
// empty window and "nothing to do yet" are the same answer.
//
// The trigger is ordinary: a paused run reuses its invocation ID, so a pending
// tool confirmation produces exactly this shape, and it did not recover when
// the tool finally answered.
func TestSlidingWindowRecoversFromABlockedInvocation(t *testing.T) {
	t.Parallel()

	all := []*session.Event{
		// inv1 opens a call nothing has answered yet.
		callEvent("blocked", "inv1", 1, "c-pending"),
		textEvent("q2", "inv2", 2, "q2"),
		modelTextEvent("a2", "inv2", 3, "a2"),
		textEvent("q3", "inv3", 4, "q3"),
		modelTextEvent("a3", "inv3", 5, "a3"),
	}

	var chosen [][]string
	for pass := 1; pass <= 4; pass++ {
		w := selectSlidingWindow(all, 2, 0)
		if len(w) == 0 {
			break
		}
		chosen = append(chosen, ids(w))
		summary, err := newSummaryEvent(w, all, genai.NewContentFromText("summary", "model"), nil)
		if err != nil {
			t.Fatalf("pass %d: newSummaryEvent() error = %v", pass, err)
		}
		summary.ID = fmt.Sprintf("s%d", pass)
		summary.InvocationID = fmt.Sprintf("e-compaction-%d", pass)
		summary.Timestamp = at(10 + pass)
		all = append(all, summary)
	}

	if len(chosen) == 0 {
		t.Fatal("selectSlidingWindow() never chose a window, so compaction is stalled")
	}
	// The pending call stays raw and visible, which is what a pending call
	// needs, and everything behind it is summarized rather than accumulating.
	for _, w := range chosen {
		if slices.Contains(w, "blocked") {
			t.Errorf("window %v covers the pending call", w)
		}
	}
	var covered []string
	for _, w := range chosen {
		covered = append(covered, w...)
	}
	for _, want := range []string{"q2", "a2", "q3", "a3"} {
		if !slices.Contains(covered, want) {
			t.Errorf("event %q was never summarized across %v", want, chosen)
		}
	}
}

// TestCoversAllOfAbsorbsAGenuineSuperset pins that a strictly wider record
// absorbs a narrower one even when it names a hole the narrower one never
// spanned.
//
// A hole outside b's range is not a disagreement. b never covered that event,
// so it had nothing to say about it, and requiring it to say so made the test
// impossible to satisfy exactly when absorption is most obviously right. The
// consequence was not a missed optimisation: neither record was ever discarded,
// so Apply materialized both summaries and the prompt grew instead of shrinking.
func TestCoversAllOfAbsorbsAGenuineSuperset(t *testing.T) {
	t.Parallel()

	a := &session.EventCompaction{
		StartTimestamp: at(10), EndTimestamp: at(50),
		ExcludedEvents: []session.EventRef{{InvocationID: "inv-x", Timestamp: at(15)}},
	}
	b := &session.EventCompaction{StartTimestamp: at(20), EndTimestamp: at(40)}

	if !coversAllOf(a, b) {
		t.Error("coversAllOf() = false, want true: a spans b, and its hole is outside b entirely")
	}
	// A hole inside b's range that b does not name is still a real
	// disagreement, and must still block absorption.
	c := &session.EventCompaction{
		StartTimestamp: at(10), EndTimestamp: at(50),
		ExcludedEvents: []session.EventRef{{InvocationID: "inv-y", Timestamp: at(30)}},
	}
	if coversAllOf(c, b) {
		t.Error("coversAllOf() = true, want false: the hole is inside b and b does not name it")
	}
}

// TestCoversAllOfComparesInstantsNotClockReadings pins that a hole is matched
// the way excludes matches one.
//
// slices.Contains compares EventRef with ==, and == on the time.Time inside it
// compares the wall clock, the monotonic reading and the *Location pointer. Two
// references naming one instant stop matching once either has been through a
// store, because a round trip drops the monotonic reading and a backend may
// return a different timezone. Neither is wrong, and treating them as different
// left both summaries in the prompt.
func TestCoversAllOfComparesInstantsNotClockReadings(t *testing.T) {
	t.Parallel()

	utc := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	loc, err := time.LoadLocation("Europe/Warsaw")
	if err != nil {
		t.Skipf("no tzdata available: %v", err)
	}
	same := utc.In(loc)

	a := &session.EventCompaction{
		StartTimestamp: utc.Add(-time.Hour), EndTimestamp: utc.Add(time.Hour),
		ExcludedEvents: []session.EventRef{{InvocationID: "inv", Timestamp: utc}},
	}
	b := &session.EventCompaction{
		StartTimestamp: utc.Add(-time.Minute), EndTimestamp: utc.Add(time.Minute),
		ExcludedEvents: []session.EventRef{{InvocationID: "inv", Timestamp: same}},
	}
	if !coversAllOf(a, b) {
		t.Error("coversAllOf() = false, want true: the two references name the same instant")
	}
}

// TestApplyKeepsOneSummaryWhenARecordIsSuperseded is the symptom the two tests
// above are the cause of, asserted where a user would feel it.
//
// A superseded record that is not discarded is materialized alongside the one
// that replaced it, so the model is shown the same turns described twice and
// the prompt is larger after compaction than before.
func TestApplyKeepsOneSummaryWhenARecordIsSuperseded(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		modelTextEvent("b", "inv1", 2, "a1"),
		compactionEvent("s1", 3, 1, 2, "older summary"),
		textEvent("c", "inv2", 4, "q2"),
		modelTextEvent("d", "inv2", 5, "a2"),
		// Spans everything s1 covered and more, and names a hole of its own
		// that lies outside s1's range, which is what the live-head hold-back
		// produces on every tail-retention pass.
		compactionEvent("s2", 6, 1, 5, "newer summary", excl("inv2", 4)),
	}

	got := ids(Apply(events))
	for _, id := range got {
		if id == "s1" {
			t.Errorf("prompt = %v, want the superseded summary gone: both summaries describe the same turns", got)
		}
	}
}

// TestTwoRecordsOverOneRangeLeaveExactlyOne pins that an identical range, within
// one branch and isolation scope, never ends up represented by both records or
// by neither.
//
// Deciding an identical range by hole comparison cannot work: the record with
// more holes covers fewer events, so it never stands in for everything the
// other does, and each can look subsumed by the other. Both were then dropped,
// the range was represented by nothing, and LatestCompactionEvent returned nil
// so the next window lost its seed and its boundary too. Position decides it.
func TestTwoRecordsOverOneRangeLeaveExactlyOne(t *testing.T) {
	t.Parallel()

	a := compactionEvent("a", 9, 1, 5, "summary A", excl("inv1", 2))
	b := compactionEvent("b", 10, 1, 5, "summary B", excl("inv2", 3))
	events := []*session.Event{
		textEvent("e1", "inv1", 1, "one"),
		textEvent("e2", "inv1", 2, "two"),
		textEvent("e3", "inv2", 3, "three"),
		a, b,
	}

	got := ids(Apply(events))
	kept := 0
	for _, id := range []string{"a", "b"} {
		if slices.Contains(got, id) {
			kept++
		}
	}
	if kept != 1 {
		t.Errorf("prompt %v keeps %d of the two records over one range, want exactly 1", got, kept)
	}
	if !slices.Contains(got, "b") {
		t.Errorf("prompt %v does not keep the later record, which is the better informed one", got)
	}
	// The survivor's holes decide coverage, so what it excludes stays raw.
	if !slices.Contains(got, "e3") {
		t.Errorf("prompt %v drops an event the surviving record names as a hole", got)
	}
	if LatestCompactionEvent(events) == nil {
		t.Error("LatestCompactionEvent() = nil, so the next window has no seed and no boundary")
	}
}

// TestAnEarlierRecordCannotEvictALaterOneItCannotCover pins that subsumption
// obeys the same positional rule as coverage.
//
// A summary never covers an event recorded after it, so a record earlier in the
// stream cannot stand in for anything appended between the two, however much
// wider its timestamp range is. Deciding subsumption on timestamps alone let an
// earlier wide record evict a later narrow one and then fail to cover the
// events the narrow one had summarized: they came back raw, and because window
// selection counts a discarded record as covering them while assembly does not,
// nothing would ever compact them again.
func TestAnEarlierRecordCannotEvictALaterOneItCannotCover(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("e1", "inv1", 1, "one"),
		compactionEvent("cWide", 3, 1, 9, "wide"),
		textEvent("e5", "inv5", 5, "five"),
		textEvent("e6", "inv6", 6, "six"),
		compactionEvent("cNarrow", 7, 5, 6, "narrow"),
	}

	got := ids(Apply(events))
	if !slices.Contains(got, "cNarrow") {
		t.Errorf("prompt %v evicted the later summary", got)
	}
	// And the events it summarized are represented by it rather than raw.
	for _, id := range []string{"e5", "e6"} {
		if slices.Contains(got, id) {
			t.Errorf("prompt %v carries %s raw, though the surviving summary covers it", got, id)
		}
	}
	// The earlier record still does its own job.
	if slices.Contains(got, "e1") {
		t.Errorf("prompt %v carries e1 raw, though the wide record covers it", got)
	}
}

// TestCoversAllOfFiltersHolesAtTheResolutionTheyAreMatchedAt pins that the hole
// filter and the hole matcher agree about precision.
//
// excludes truncates before matching, so a reference a few hundred nanoseconds
// outside a range still names an event that truncates inside it. Filtering at
// raw precision discarded that reference, and the record was then judged to
// cover everything the other did and allowed to replace it, losing a summary
// and putting its events back in the prompt raw.
func TestCoversAllOfFiltersHolesAtTheResolutionTheyAreMatchedAt(t *testing.T) {
	t.Parallel()

	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	// b's bounds carry sub-microsecond precision, as a wall-clock timestamp
	// does. The event sits inside them; its stored reference lost 500ns
	// somewhere and now reads as just before the start, while still naming the
	// same event because both truncate to the same microsecond.
	eventTS := base.Add(2*time.Microsecond + 600*time.Nanosecond)
	holeTS := base.Add(2*time.Microsecond + 100*time.Nanosecond)
	a := &session.EventCompaction{
		StartTimestamp: base, EndTimestamp: base.Add(10 * time.Microsecond),
		ExcludedEvents: []session.EventRef{{InvocationID: "inv", Timestamp: holeTS}},
	}
	b := &session.EventCompaction{
		StartTimestamp: base.Add(2*time.Microsecond + 500*time.Nanosecond),
		EndTimestamp:   base.Add(8 * time.Microsecond),
	}

	// The reference and the event are the same event as far as matching goes.
	ev := &session.Event{InvocationID: "inv", Timestamp: eventTS}
	if !excludes(a, ev) {
		t.Fatal("setup: the reference does not name the event, so this is not the case under test")
	}
	if !inRange(ev, b) && !excludes(b, ev) {
		t.Fatal("setup: the event is not inside b's range, so this is not the case under test")
	}

	if coversAllOf(a, b) {
		t.Error("coversAllOf() = true: a may replace b, but a excludes an event that lands inside b's range")
	}
}

// TestWindowNeverEndsBetweenACallAndItsResponse pins that pulling the cut off a
// timestamp tie cannot land it on an unanswered call.
//
// The balance scan and the tie trim used to run in sequence: find the longest
// balanced prefix, then walk the cut backwards past every event sharing the
// boundary timestamp. The walk did not re-check balance, so it could stop after
// a call and before its response. The summary then swallowed the call, the
// response was left unpairable, and prompt assembly drops an unpairable
// response without saying so, which is a tool result reaching the model neither
// raw nor summarized.
//
// Ties are expected by construction rather than exotic: storage truncates
// timestamps to microseconds.
func TestWindowNeverEndsBetweenACallAndItsResponse(t *testing.T) {
	t.Parallel()

	call := callEvent("call", "inv1", 1, "c1")
	response := responseEvent("response", "inv1", 2, "c1")
	call2 := callEvent("call2", "inv1", 2, "c2")

	got := longestSelfContainedPrefix([]*session.Event{call, response, call2})

	// Whatever it returns must leave no call unanswered inside it.
	open := map[string]bool{}
	for _, ev := range got {
		for _, r := range utils.FunctionResponses(utils.Content(ev)) {
			delete(open, r.ID)
		}
		for _, c := range utils.FunctionCalls(utils.Content(ev)) {
			open[c.ID] = true
		}
	}
	if len(open) != 0 {
		t.Errorf("window %v ends with %d unanswered call(s), so a summary would swallow a call whose response it does not cover",
			ids(got), len(open))
	}
	// And it must not split the tied pair at t2.
	if slices.Contains(ids(got), "response") && !slices.Contains(ids(got), "call2") {
		t.Errorf("window %v keeps one of two events sharing a timestamp, so the other is covered but not summarized", ids(got))
	}
}

// onScope puts ev on a branch and isolation scope.
func onScope(ev *session.Event, branch, isolation string) *session.Event {
	ev.Branch, ev.IsolationScope = branch, isolation
	return ev
}

// withRequests makes ev request a tool confirmation and credentials for the
// given call IDs; an empty ID requests nothing of that kind.
func withRequests(ev *session.Event, confirmation, auth string) *session.Event {
	if confirmation != "" {
		ev.Actions.RequestedToolConfirmations = map[string]toolconfirmation.ToolConfirmation{confirmation: {}}
	}
	if auth != "" {
		ev.Actions.RequestedAuthConfigs = map[string]toolauth.Config{auth: {}}
	}
	return ev
}

// longRunning marks every function call of ev as a long-running tool call.
func longRunning(ev *session.Event) *session.Event {
	for _, call := range utils.FunctionCalls(utils.Content(ev)) {
		ev.LongRunningToolIDs = append(ev.LongRunningToolIDs, call.ID)
	}
	return ev
}

// compactPasses runs selection and stores a summary of what it chose, up to
// passes times or until it chooses nothing, the way the runner's catch-up loop
// does at the end of one turn. It returns the windows chosen and the events
// left raw once the summaries are applied.
func compactPasses(t *testing.T, all []*session.Event, interval, overlap, passes int) (chosen [][]string, raw []string) {
	t.Helper()
	for pass := 1; pass <= passes; pass++ {
		w := selectSlidingWindow(all, interval, overlap)
		if len(w) == 0 {
			break
		}
		chosen = append(chosen, ids(w))
		summary, err := newSummaryEvent(w, all, genai.NewContentFromText("summary", "model"), nil)
		if err != nil {
			t.Fatalf("pass %d: newSummaryEvent() error = %v", pass, err)
		}
		summary.ID = fmt.Sprintf("s%d", pass)
		summary.InvocationID = fmt.Sprintf("e-compaction-%d", pass)
		summary.Timestamp = at(100 + pass)
		all = append(all, summary)
	}
	for _, ev := range Apply(all) {
		if !hasCompaction(ev) {
			raw = append(raw, ev.ID)
		}
	}
	return chosen, raw
}

// TestSlidingWindowSummarizesOneScopePerPass pins that a window covers every
// event of one branch and isolation scope across the interval, rather than
// stopping where the scope first changes.
//
// Cutting at the first change left a turn that fans out to parallel nodes in
// one piece per change, and the runner stored one summary per turn, so the
// backlog grew with every turn. Filtering to one scope takes one summary per
// scope per interval, and the other scopes' events inside the range stay raw
// until a summary of their own covers them.
func TestSlidingWindowSummarizesOneScopePerPass(t *testing.T) {
	t.Parallel()

	turn := func(inv string, ts int) []*session.Event {
		return []*session.Event{
			textEvent(inv+"-q", inv, ts, "question"),
			onScope(modelTextEvent(inv+"-a", inv, ts+1, "node a"), "fan.node_a", ""),
			onScope(modelTextEvent(inv+"-b", inv, ts+2, "node b"), "fan.node_b", ""),
			onScope(modelTextEvent(inv+"-t", inv, ts+3, "task"), "", "task-1"),
			modelTextEvent(inv+"-r", inv, ts+4, "answer"),
		}
	}
	all := append(turn("inv1", 1), turn("inv2", 10)...)

	if got, want := ids(selectSlidingWindow(all, 2, 0)), []string{"inv1-q", "inv1-r", "inv2-q", "inv2-r"}; !slices.Equal(got, want) {
		t.Errorf("first window = %v, want every root event of both invocations %v", got, want)
	}

	chosen, raw := compactPasses(t, all, 2, 0, 10)
	want := [][]string{
		{"inv1-q", "inv1-r", "inv2-q", "inv2-r"},
		{"inv1-a", "inv2-a"},
		{"inv1-b", "inv2-b"},
		{"inv1-t", "inv2-t"},
	}
	if diff := cmp.Diff(want, chosen); diff != "" {
		t.Errorf("windows across passes mismatch (-want +got):\n%s", diff)
	}
	if len(raw) != 0 {
		t.Errorf("events left raw after every scope was summarized: %v", raw)
	}
}

// TestSlidingWindowSkipsAScopeItCannotSummarize pins that a scope holding
// nothing summarizable yet does not stop the others.
//
// node_a's call is awaiting an answer and is the oldest uncovered event, so a
// window built from the oldest event's scope alone came back empty on every
// pass, and the root's finished turns behind it were never summarized.
func TestSlidingWindowSkipsAScopeItCannotSummarize(t *testing.T) {
	t.Parallel()

	all := []*session.Event{
		onScope(callEvent("pending", "inv1", 1, "c-pending"), "fan.node_a", ""),
		textEvent("q1", "inv1", 2, "q1"),
		modelTextEvent("a1", "inv1", 3, "a1"),
		textEvent("q2", "inv2", 4, "q2"),
		modelTextEvent("a2", "inv2", 5, "a2"),
	}
	if got, want := ids(selectSlidingWindow(all, 2, 0)), []string{"q1", "a1", "q2", "a2"}; !slices.Equal(got, want) {
		t.Errorf("selectSlidingWindow() = %v, want the root's finished turns %v", got, want)
	}
}

// TestSlidingWindowNeverResummarizesOnlyTheOverlap pins that a window always
// holds an event no summary stands in for yet.
//
// With overlap, the window opens on events an earlier summary already covers,
// and a run can end up holding nothing else: the self-contained prefix stops
// inside the overlap when the first new event opens a call nothing has
// answered, and a scope present only in the overlap has no new events at all.
// Summarizing such a run again changes nothing, and the runner repeats passes
// while each stores a summary, so it would spend every pass of every turn on
// the same window.
func TestSlidingWindowNeverResummarizesOnlyTheOverlap(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		all  []*session.Event
		want []string
	}{
		{
			name: "prefix stops inside the overlap",
			all: []*session.Event{
				textEvent("q1", "inv1", 1, "q1"),
				modelTextEvent("a1", "inv1", 2, "a1"),
				compactionEvent("s1", 3, 1, 2, "summary of inv1"),
				callEvent("pending", "inv2", 4, "c-pending"),
				textEvent("q3", "inv3", 5, "q3"),
				modelTextEvent("a3", "inv3", 6, "a3"),
			},
			want: []string{"q3", "a3"},
		},
		{
			// The step past the blocked call first finds a finished tool
			// exchange that also sits in the overlap, and has to keep going.
			name: "tool exchange in the overlap before the blocked call",
			all: []*session.Event{
				textEvent("q1", "inv1", 1, "q1"),
				callEvent("c1", "inv1", 2, "c1"),
				responseEvent("r1", "inv1", 3, "c1"),
				modelTextEvent("a1", "inv1", 4, "a1"),
				compactionEvent("s1", 5, 1, 4, "summary of inv1"),
				callEvent("pending", "inv2", 6, "c-pending"),
				textEvent("q3", "inv3", 7, "q3"),
				modelTextEvent("a3", "inv3", 8, "a3"),
			},
			want: []string{"q3", "a3"},
		},
		{
			name: "scope present only in the overlap",
			all: []*session.Event{
				onScope(callEvent("y1", "inv1", 1, "c1"), "fan.node_a", ""),
				onScope(responseEvent("y2", "inv1", 2, "c1"), "fan.node_a", ""),
				onScope(modelTextEvent("y3", "inv1", 3, "node a"), "fan.node_a", ""),
				textEvent("q1", "inv1", 4, "q1"),
				modelTextEvent("a1", "inv1", 5, "a1"),
				compactionEvent("s1", 6, 1, 5, "summary of inv1"),
				textEvent("q2", "inv2", 7, "q2"),
				modelTextEvent("a2", "inv2", 8, "a2"),
				textEvent("q3", "inv3", 9, "q3"),
				modelTextEvent("a3", "inv3", 10, "a3"),
			},
			want: []string{"q1", "a1", "q2", "a2", "q3", "a3"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := ids(selectSlidingWindow(tc.all, 2, 1)); !slices.Equal(got, tc.want) {
				t.Errorf("selectSlidingWindow() = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestSlidingWindowDrainsBranchesWithOverlap pins that overlap and a branch
// change together still let every turn be summarized.
//
// The overlapped invocation opens the window, and its first event fixed the
// scope, so the window was that invocation's root events alone: already
// summarized, chosen again on every pass, and never reaching the new turns.
func TestSlidingWindowDrainsBranchesWithOverlap(t *testing.T) {
	t.Parallel()

	turn := func(inv string, ts int) []*session.Event {
		return []*session.Event{
			textEvent(inv+"-q", inv, ts, "question"),
			onScope(modelTextEvent(inv+"-a", inv, ts+1, "node a"), "fan.node_a", ""),
			modelTextEvent(inv+"-r", inv, ts+2, "answer"),
		}
	}
	var all []*session.Event
	for i := 1; i <= 3; i++ {
		all = append(all, turn(fmt.Sprintf("inv%d", i), i*10)...)
	}
	_, raw := compactPasses(t, all, 1, 1, 20)
	if len(raw) != 0 {
		t.Errorf("events left raw with overlap 1: %v", raw)
	}
}

// TestSlidingWindowMovesPastEventsTiedAcrossScopes pins that two events of one
// invocation on different scopes in the same microsecond do not stall the
// window, and stay out of it along with any tool call or response paired with
// them.
//
// A hole is keyed by invocation and timestamp and matched at microsecond
// precision, so the hole one scope's summary names for the other scope's event
// matches its own event too, and neither can be covered. Selection kept
// offering them, so every pass re-summarized the same event and the
// invocations behind them were never compacted. The SQL backend stores
// microseconds, so parallel nodes produce such ties.
func TestSlidingWindowMovesPastEventsTiedAcrossScopes(t *testing.T) {
	t.Parallel()

	// subMicro is an event at ns nanoseconds past second ts.
	subMicro := func(ev *session.Event, ts, ns int) *session.Event {
		ev.Timestamp = at(ts).Add(time.Duration(ns))
		return ev
	}
	tests := []struct {
		name       string
		events     []*session.Event
		interval   int
		wantChosen [][]string
		wantRaw    []string
	}{
		{
			name: "branch tie",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(modelTextEvent("n0", "inv0", 2, "node a"), "fan.node_a", ""),
				modelTextEvent("a0", "inv0", 2, "a0"),
				textEvent("q1", "inv1", 3, "q1"),
				modelTextEvent("r1", "inv1", 4, "r1"),
				textEvent("q2", "inv2", 5, "q2"),
				modelTextEvent("r2", "inv2", 6, "r2"),
			},
			wantChosen: [][]string{{"q0"}, {"q1", "r1"}, {"q2", "r2"}},
			wantRaw:    []string{"n0", "a0"},
		},
		{
			// The tied scope comes first, so a window offering it would pick
			// it on every pass.
			name: "tied scope first",
			events: []*session.Event{
				onScope(modelTextEvent("n0", "inv0", 1, "node a"), "fan.node_a", ""),
				textEvent("q0", "inv0", 1, "q0"),
				modelTextEvent("a0", "inv0", 2, "a0"),
				textEvent("q1", "inv1", 3, "q1"),
				modelTextEvent("r1", "inv1", 4, "r1"),
			},
			wantChosen: [][]string{{"a0"}, {"q1", "r1"}},
			wantRaw:    []string{"n0", "q0"},
		},
		{
			name: "isolation scope tie",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(modelTextEvent("n0", "inv0", 2, "task"), "", "task-1"),
				modelTextEvent("a0", "inv0", 2, "a0"),
				textEvent("q1", "inv1", 3, "q1"),
				modelTextEvent("r1", "inv1", 4, "r1"),
			},
			wantChosen: [][]string{{"q0"}, {"q1", "r1"}},
			wantRaw:    []string{"n0", "a0"},
		},
		{
			// The in-memory service keeps nanoseconds, so these differ, but
			// holes match at microseconds and cannot tell them apart.
			name: "same microsecond",
			events: []*session.Event{
				subMicro(textEvent("p0", "inv0", 0, "p0"), 1, 100),
				subMicro(onScope(modelTextEvent("na0", "inv0", 0, "node a"), "fan.node_a", ""), 1, 300),
				subMicro(modelTextEvent("ans0", "inv0", 0, "ans0"), 1, 500),
				textEvent("q1", "inv1", 3, "q1"),
				modelTextEvent("r1", "inv1", 4, "r1"),
			},
			wantChosen: [][]string{{"q1", "r1"}},
			wantRaw:    []string{"p0", "na0", "ans0"},
		},
		{
			// n0 is appended after the summary that covered its twin a0, so
			// nothing covers it, and a summary of it would still name a0 as a
			// hole and so exclude itself.
			name: "tie with a covered event",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				modelTextEvent("a0", "inv0", 2, "a0"),
				compactionEvent("s0", 3, 1, 2, "summary of inv0"),
				onScope(modelTextEvent("n0", "inv0", 2, "node a"), "fan.node_a", ""),
				textEvent("q1", "inv1", 4, "q1"),
				modelTextEvent("r1", "inv1", 5, "r1"),
			},
			wantChosen: [][]string{{"q1", "r1"}},
			wantRaw:    []string{"n0"},
		},
		{
			// Summarizing the response while the tied call stays raw leaves an
			// unanswered call, which prompt assembly drops.
			name: "tied call keeps its response",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("c0", "inv0", 2, "c1"),
				onScope(modelTextEvent("n0", "inv0", 2, "node a"), "fan.node_a", ""),
				responseEvent("r0", "inv0", 3, "c1"),
				modelTextEvent("a0", "inv0", 4, "a0"),
				textEvent("q1", "inv1", 5, "q1"),
				modelTextEvent("r1", "inv1", 6, "r1"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "r1"}},
			wantRaw:    []string{"c0", "n0", "r0"},
		},
		{
			name: "tied response keeps its call",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("c0", "inv0", 2, "c1"),
				responseEvent("r0", "inv0", 3, "c1"),
				onScope(modelTextEvent("n0", "inv0", 3, "node a"), "fan.node_a", ""),
				modelTextEvent("a0", "inv0", 4, "a0"),
				textEvent("q1", "inv1", 5, "q1"),
				modelTextEvent("r1", "inv1", 6, "r1"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "r1"}},
			wantRaw:    []string{"c0", "r0", "n0"},
		},
		{
			// A pending call pins the start of the slice. Offering the tied a1
			// put it in every later window, so it was summarized again on each
			// turn and each summary spanned back to it, naming one more hole.
			name: "behind a pending call",
			events: []*session.Event{
				callEvent("pend", "inv0", 1, "c-pending"),
				textEvent("q1", "inv1", 2, "q1"),
				onScope(modelTextEvent("n1", "inv1", 3, "node a"), "fan.node_a", ""),
				modelTextEvent("a1", "inv1", 3, "a1"),
				textEvent("q2", "inv2", 4, "q2"),
				modelTextEvent("r2", "inv2", 5, "r2"),
				textEvent("q3", "inv3", 6, "q3"),
				modelTextEvent("r3", "inv3", 7, "r3"),
			},
			interval:   2,
			wantChosen: [][]string{{"q1"}, {"q2", "r2"}, {"q3", "r3"}},
			wantRaw:    []string{"pend", "n1", "a1"},
		},
		{
			// r0 is kept out as c0's partner, so x0, which shares its instant
			// and so its holes, has to be kept out with it, or a summary of
			// x0 names r0 and excludes itself on every pass.
			name: "event at a partner's instant",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("c0", "inv0", 2, "c1"),
				onScope(modelTextEvent("n0", "inv0", 2, "node a"), "fan.node_a", ""),
				responseEvent("r0", "inv0", 3, "c1"),
				modelTextEvent("x0", "inv0", 3, "x0"),
				modelTextEvent("a0", "inv0", 4, "a0"),
				textEvent("q1", "inv1", 5, "q1"),
				modelTextEvent("r1", "inv1", 6, "r1"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "r1"}},
			wantRaw:    []string{"c0", "n0", "r0", "x0"},
		},
		{
			name: "tied confirmation request keeps its response",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				withRequests(modelTextEvent("ask", "inv0", 2, "ask"), "c1", ""),
				onScope(modelTextEvent("n0", "inv0", 2, "node a"), "fan.node_a", ""),
				responseEvent("r0", "inv0", 3, "c1"),
				modelTextEvent("a0", "inv0", 4, "a0"),
				textEvent("q1", "inv1", 5, "q1"),
				modelTextEvent("r1", "inv1", 6, "r1"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "r1"}},
			wantRaw:    []string{"ask", "n0", "r0"},
		},
		{
			name: "tied auth request keeps its response",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				withRequests(modelTextEvent("ask", "inv0", 2, "ask"), "", "c1"),
				onScope(modelTextEvent("n0", "inv0", 2, "node a"), "fan.node_a", ""),
				responseEvent("r0", "inv0", 3, "c1"),
				modelTextEvent("a0", "inv0", 4, "a0"),
				textEvent("q1", "inv1", 5, "q1"),
				modelTextEvent("r1", "inv1", 6, "r1"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "r1"}},
			wantRaw:    []string{"ask", "n0", "r0"},
		},
		{
			name: "response with no invocation ID keeps its tied call",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("c0", "inv0", 2, "c1"),
				onScope(modelTextEvent("n0", "inv0", 2, "node a"), "fan.node_a", ""),
				responseEvent("r0", "", 3, "c1"),
				modelTextEvent("a0", "inv0", 4, "a0"),
				textEvent("q1", "inv1", 5, "q1"),
				modelTextEvent("r1", "inv1", 6, "r1"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "r1"}},
			wantRaw:    []string{"c0", "n0", "r0"},
		},
		{
			// Holes of events with no invocation ID are keyed by "" and the
			// timestamp, so these tie like any others. Offered behind the
			// pending call, e1 went into every window and excluded itself.
			name: "events with no invocation ID tied behind a pending call",
			events: []*session.Event{
				callEvent("pend", "inv0", 1, "c-pending"),
				textEvent("e1", "", 2, "e1"),
				onScope(modelTextEvent("e2", "", 2, "e2"), "fan.node_a", ""),
				textEvent("q1", "inv1", 3, "q1"),
				modelTextEvent("r1", "inv1", 4, "r1"),
				textEvent("q2", "inv2", 5, "q2"),
				modelTextEvent("r2", "inv2", 6, "r2"),
			},
			interval:   2,
			wantChosen: [][]string{{"q1", "r1"}, {"q2", "r2"}},
			wantRaw:    []string{"pend", "e1", "e2"},
		},
		{
			// The model reused call ID x in a later turn. Only the exchange
			// paired with the tied call stays raw.
			name: "reused call ID",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("c0", "inv0", 2, "x"),
				onScope(modelTextEvent("n0", "inv0", 2, "node a"), "fan.node_a", ""),
				responseEvent("r0", "inv0", 3, "x"),
				textEvent("q1", "inv1", 4, "q1"),
				callEvent("c1", "inv1", 5, "x"),
				responseEvent("r1", "inv1", 6, "x"),
				modelTextEvent("a1", "inv1", 7, "a1"),
				textEvent("q2", "inv2", 8, "q2"),
				modelTextEvent("a2", "inv2", 9, "a2"),
			},
			wantChosen: [][]string{{"q0"}, {"q1", "c1", "r1", "a1"}, {"q2", "a2"}},
			wantRaw:    []string{"c0", "n0", "r0"},
		},
		{
			// Parallel branches reuse call_0 while both calls are open, as a
			// provider numbering IDs per response does. Which call rA answers
			// cannot be told, so both exchanges stay raw with the tied cA.
			// Pairing one call per response crossed them: rA took cB, so rA
			// was summarized while cA stayed raw, and cB, uncovered but not
			// kept raw, pinned every later window.
			name: "parallel branches reusing an open call ID",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(callEvent("cA", "inv0", 2, "call_0"), "fan.a", ""),
				onScope(modelTextEvent("nX", "inv0", 2, "x"), "fan.x", ""),
				onScope(callEvent("cB", "inv0", 3, "call_0"), "fan.b", ""),
				onScope(responseEvent("rA", "inv0", 4, "call_0"), "fan.a", ""),
				onScope(responseEvent("rB", "inv0", 5, "call_0"), "fan.b", ""),
				onScope(modelTextEvent("aA", "inv0", 6, "aA"), "fan.a", ""),
				textEvent("q1", "inv1", 7, "q1"),
				modelTextEvent("a1", "inv1", 8, "a1"),
			},
			wantChosen: [][]string{{"q0"}, {"aA"}, {"q1", "a1"}},
			wantRaw:    []string{"cA", "nX", "cB", "rA", "rB"},
		},
		{
			// A long-running tool answers its call once with a placeholder and
			// again with the result. The placeholder closing the call must not
			// leave the result unpaired, or it is summarized while the call
			// stays raw. The long-running marker plays no part in this row:
			// r falls back to the group p closed, which holds c anyway. It
			// matters once another turn reuses the ID, a row of
			// TestSlidingWindowKeepsEachExchangeWhole.
			name: "tied long-running call keeps its final response",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				longRunning(callEvent("c", "inv0", 2, "lr")),
				onScope(modelTextEvent("n0", "inv0", 2, "node a"), "fan.node_a", ""),
				responseEvent("p", "inv0", 3, "lr"),
				modelTextEvent("a0", "inv0", 4, "a0"),
				responseEvent("r", "inv1", 5, "lr"),
				modelTextEvent("a1", "inv1", 6, "a1"),
				textEvent("q2", "inv2", 7, "q2"),
				modelTextEvent("a2", "inv2", 8, "a2"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"a1"}, {"q2", "a2"}},
			wantRaw:    []string{"c", "n0", "p", "r"},
		},
		{
			// r may answer either open call, so both stay raw with it.
			name: "two open calls sharing an ID, the first tied",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("c0", "inv0", 2, "x"),
				onScope(modelTextEvent("n0", "inv0", 2, "node a"), "fan.node_a", ""),
				callEvent("c1", "inv0", 3, "x"),
				responseEvent("r", "inv0", 4, "x"),
				modelTextEvent("a0", "inv0", 5, "a0"),
				textEvent("q1", "inv1", 6, "q1"),
				modelTextEvent("a1", "inv1", 7, "a1"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "a1"}},
			wantRaw:    []string{"c0", "n0", "c1", "r"},
		},
		{
			// r is c's partner but already summarized, so c's tie keeps
			// nothing at r's instant raw: u, appended there after the summary,
			// is summarized as usual.
			name: "covered partner of a tied call",
			events: []*session.Event{
				textEvent("qA", "invA", 1, "qA"),
				compactionEvent("s0", 2, 1, 1, "summary of invA"),
				callEvent("c", "inv0", 2, "x"),
				onScope(modelTextEvent("n", "inv0", 2, "node a"), "fan.node_a", ""),
				textEvent("q1", "inv1", 4, "q1"),
				responseEvent("r", "", 5, "x"),
				compactionEvent("s1", 6, 5, 5, "summary of r"),
				modelTextEvent("u", "", 5, "u"),
				modelTextEvent("a1", "inv1", 6, "a1"),
			},
			wantChosen: [][]string{{"q1", "r", "u", "a1"}},
			wantRaw:    []string{"c", "n"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			chosen, raw := compactPasses(t, tt.events, max(1, tt.interval), 0, 8)
			if diff := cmp.Diff(tt.wantChosen, chosen); diff != "" {
				t.Errorf("windows across passes mismatch (-want +got):\n%s", diff)
			}
			// The tied events stay raw: visible, not lost.
			if diff := cmp.Diff(tt.wantRaw, raw); diff != "" {
				t.Errorf("events left raw mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestSlidingWindowKeepsEachExchangeWhole pins how uncoverableEvents links
// calls and responses by ID: a linked exchange with a stuck member, by a tie
// or by a partner on another scope, stays raw as far as the links reach. The
// links approximate pairing, so some rows pin a known split rather than a
// whole exchange.
//
// Each earlier rule split some shape that a later one was written for, so
// every shape seen so far has a row here.
func TestSlidingWindowKeepsEachExchangeWhole(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		events     []*session.Event
		wantChosen [][]string
		wantRaw    []string
	}{
		{
			// rA answers both open calls, cC reopens call_0 before rB
			// arrives, and rB must stay with cB as well as cC.
			name: "ID reopened before a late response, first call tied",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(callEvent("cA", "inv0", 2, "call_0"), "fan.a", ""),
				onScope(modelTextEvent("nX", "inv0", 2, "x"), "fan.x", ""),
				onScope(callEvent("cB", "inv0", 3, "call_0"), "fan.b", ""),
				onScope(responseEvent("rA", "inv0", 4, "call_0"), "fan.a", ""),
				onScope(callEvent("cC", "inv0", 5, "call_0"), "fan.c", ""),
				onScope(responseEvent("rB", "inv0", 6, "call_0"), "fan.b", ""),
				onScope(responseEvent("rC", "inv0", 7, "call_0"), "fan.c", ""),
				onScope(modelTextEvent("aA", "inv0", 8, "aA"), "fan.a", ""),
				textEvent("q1", "inv1", 9, "q1"),
				modelTextEvent("a1", "inv1", 10, "a1"),
			},
			wantChosen: [][]string{{"q0"}, {"aA"}, {"q1", "a1"}},
			wantRaw:    []string{"cA", "nX", "cB", "rA", "cC", "rB", "rC"},
		},
		{
			name: "ID reopened before a late response, reopening call tied",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(callEvent("cA", "inv0", 2, "call_0"), "fan.a", ""),
				onScope(callEvent("cB", "inv0", 3, "call_0"), "fan.b", ""),
				onScope(responseEvent("rA", "inv0", 4, "call_0"), "fan.a", ""),
				onScope(callEvent("cC", "inv0", 5, "call_0"), "fan.c", ""),
				onScope(modelTextEvent("nX", "inv0", 5, "x"), "fan.x", ""),
				onScope(responseEvent("rB", "inv0", 6, "call_0"), "fan.b", ""),
				onScope(responseEvent("rC", "inv0", 7, "call_0"), "fan.c", ""),
				onScope(modelTextEvent("aA", "inv0", 8, "aA"), "fan.a", ""),
				textEvent("q1", "inv1", 9, "q1"),
				modelTextEvent("a1", "inv1", 10, "a1"),
			},
			wantChosen: [][]string{{"q0"}, {"aA"}, {"q1", "a1"}},
			wantRaw:    []string{"cA", "cB", "rA", "cC", "nX", "rB", "rC"},
		},
		{
			// The same in one scope, where no cross-scope link hides it: rB
			// may answer cB, so it stays raw with the tied cA.
			name: "ID reopened before a late response, one scope",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("cA", "inv0", 2, "call_0"),
				onScope(modelTextEvent("nX", "inv0", 2, "x"), "fan.x", ""),
				callEvent("cB", "inv0", 3, "call_0"),
				responseEvent("rA", "inv0", 4, "call_0"),
				callEvent("cC", "inv0", 5, "call_0"),
				responseEvent("rB", "inv0", 6, "call_0"),
				responseEvent("rC", "inv0", 7, "call_0"),
				modelTextEvent("a0", "inv0", 8, "a0"),
				textEvent("q1", "inv1", 9, "q1"),
				modelTextEvent("a1", "inv1", 10, "a1"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "a1"}},
			wantRaw:    []string{"cA", "nX", "cB", "rA", "cC", "rB", "rC"},
		},
		{
			// Branch a's next model turn reuses call_0 before branch b's
			// response arrives.
			name: "branch reuses an ID before the other branch's response",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(callEvent("cA", "inv0", 2, "call_0"), "fan.a", ""),
				onScope(callEvent("cB", "inv0", 3, "call_0"), "fan.b", ""),
				onScope(modelTextEvent("nX", "inv0", 3, "x"), "fan.x", ""),
				onScope(responseEvent("rA", "inv0", 4, "call_0"), "fan.a", ""),
				onScope(callEvent("cA2", "inv0", 5, "call_0"), "fan.a", ""),
				onScope(responseEvent("rB", "inv0", 6, "call_0"), "fan.b", ""),
				onScope(responseEvent("rA2", "inv0", 7, "call_0"), "fan.a", ""),
				onScope(modelTextEvent("aA", "inv0", 8, "aA"), "fan.a", ""),
				textEvent("q1", "inv1", 9, "q1"),
				modelTextEvent("a1", "inv1", 10, "a1"),
			},
			wantChosen: [][]string{{"q0"}, {"aA"}, {"q1", "a1"}},
			wantRaw:    []string{"cA", "cB", "nX", "rA", "cA2", "rB", "rA2"},
		},
		{
			// A graph workflow's input request is stamped with the node's
			// branch and answered on the root's branch "". No scoped summary
			// holds both, so both stay raw with no tie anywhere.
			name: "call and response on different scopes, untied",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(longRunning(callEvent("c", "inv0", 2, "req_1")), "wf@1", ""),
				responseEvent("r", "inv0", 3, "req_1"),
				onScope(modelTextEvent("a", "inv0", 4, "done"), "wf@1", ""),
				textEvent("q1", "inv1", 5, "q1"),
				modelTextEvent("a1", "inv1", 6, "a1"),
			},
			wantChosen: [][]string{{"q0"}, {"a"}, {"q1", "a1"}},
			wantRaw:    []string{"c", "r"},
		},
		{
			// r is already summarized. c can never join a run of its own
			// scope, since its response is not in it, so it stays raw rather
			// than uncovered for ever, which held every later turn raw.
			name: "call on another scope from its already summarized response",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(longRunning(callEvent("c", "inv0", 2, "req_1")), "wf@1", ""),
				responseEvent("r", "inv0", 3, "req_1"),
				compactionEvent("s0", 4, 1, 3, "summary of q0 and r", excl("inv0", 2)),
				onScope(modelTextEvent("a", "inv0", 5, "done"), "wf@1", ""),
				textEvent("q1", "inv1", 6, "q1"),
				modelTextEvent("a1", "inv1", 7, "a1"),
			},
			wantChosen: [][]string{{"a"}, {"q1", "a1"}},
			wantRaw:    []string{"c"},
		},
		{
			name: "call and response on different isolation scopes, untied",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(callEvent("c", "inv0", 2, "t_1"), "", "task-1"),
				responseEvent("r", "inv0", 3, "t_1"),
				onScope(modelTextEvent("a", "inv0", 4, "done"), "", "task-1"),
				textEvent("q1", "inv1", 5, "q1"),
				modelTextEvent("a1", "inv1", 6, "a1"),
			},
			wantChosen: [][]string{{"q0"}, {"a"}, {"q1", "a1"}},
			wantRaw:    []string{"c", "r"},
		},
		{
			// The cost of the invariant: which call each response answers
			// cannot be told, so the branches' exchanges are linked across
			// scopes and stay raw, though nothing is tied.
			name: "parallel branches reusing an open ID, untied",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(callEvent("cA", "inv0", 2, "call_0"), "fan.a", ""),
				onScope(callEvent("cB", "inv0", 3, "call_0"), "fan.b", ""),
				onScope(responseEvent("rA", "inv0", 4, "call_0"), "fan.a", ""),
				onScope(responseEvent("rB", "inv0", 5, "call_0"), "fan.b", ""),
				onScope(modelTextEvent("aA", "inv0", 6, "aA"), "fan.a", ""),
				textEvent("q1", "inv1", 7, "q1"),
				modelTextEvent("a1", "inv1", 8, "a1"),
			},
			wantChosen: [][]string{{"q0"}, {"aA"}, {"q1", "a1"}},
			wantRaw:    []string{"cA", "cB", "rA", "rB"},
		},
		{
			// Another turn reuses the ID between a long-running call's
			// placeholder and its final result. r answers c, not c2, so it
			// stays raw with the tied c.
			name: "long-running call's final result after another turn reuses the ID",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				longRunning(callEvent("c", "inv0", 2, "call_0")),
				onScope(modelTextEvent("n0", "inv0", 2, "node"), "fan.node_a", ""),
				responseEvent("p", "inv0", 3, "call_0"),
				modelTextEvent("a0", "inv0", 4, "a0"),
				textEvent("q1", "inv1", 5, "q1"),
				callEvent("c2", "inv1", 6, "call_0"),
				responseEvent("r2", "inv1", 7, "call_0"),
				modelTextEvent("a1", "inv1", 8, "a1"),
				responseEvent("r", "inv2", 9, "call_0"),
				modelTextEvent("a2", "inv2", 10, "a2"),
				textEvent("q3", "inv3", 11, "q3"),
				modelTextEvent("a3", "inv3", 12, "a3"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "a1"}, {"a2"}, {"q3", "a3"}},
			wantRaw:    []string{"c", "n0", "p", "c2", "r2", "r"},
		},
		{
			// pA and pB answered both calls and are already summarized, so
			// only a link from the surplus r to the whole group they closed,
			// not to one of its calls, keeps r raw with the tied call.
			name: "surplus response after covered responses closed two calls, first tied",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("cA", "inv0", 2, "x"),
				onScope(modelTextEvent("nX", "inv0", 2, "x"), "fan.x", ""),
				callEvent("cB", "inv0", 3, "x"),
				responseEvent("pA", "inv0", 4, "x"),
				responseEvent("pB", "inv0", 5, "x"),
				compactionEvent("s1", 6, 4, 5, "summary of pA and pB"),
				responseEvent("r", "inv0", 7, "x"),
				modelTextEvent("a0", "inv0", 8, "a0"),
				textEvent("q1", "inv1", 9, "q1"),
				modelTextEvent("a1", "inv1", 10, "a1"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "a1"}},
			wantRaw:    []string{"cA", "nX", "cB", "r"},
		},
		{
			name: "surplus response after covered responses closed two calls, last tied",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("cA", "inv0", 2, "x"),
				callEvent("cB", "inv0", 3, "x"),
				onScope(modelTextEvent("nX", "inv0", 3, "x"), "fan.x", ""),
				responseEvent("pA", "inv0", 4, "x"),
				responseEvent("pB", "inv0", 5, "x"),
				compactionEvent("s1", 6, 4, 5, "summary of pA and pB"),
				responseEvent("r", "inv0", 7, "x"),
				modelTextEvent("a0", "inv0", 8, "a0"),
				textEvent("q1", "inv1", 9, "q1"),
				modelTextEvent("a1", "inv1", 10, "a1"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "a1"}},
			wantRaw:    []string{"cA", "cB", "nX", "r"},
		},
		{
			// cO was never answered. A later invocation reusing its ID starts
			// a new exchange, so cO links to r1 only and the turns after it
			// are summarized as usual.
			name: "unanswered call, then turns reusing its ID",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("cO", "inv0", 2, "call_0"),
				textEvent("q1", "inv1", 3, "q1"),
				callEvent("c1", "inv1", 4, "call_0"),
				onScope(modelTextEvent("n1", "inv1", 4, "x"), "fan.x", ""),
				responseEvent("r1", "inv1", 5, "call_0"),
				modelTextEvent("a1", "inv1", 6, "a1"),
				textEvent("q2", "inv2", 7, "q2"),
				callEvent("c2", "inv2", 8, "call_0"),
				responseEvent("r2", "inv2", 9, "call_0"),
				modelTextEvent("a2", "inv2", 10, "a2"),
				textEvent("q3", "inv3", 11, "q3"),
				callEvent("c3", "inv3", 12, "call_0"),
				responseEvent("r3", "inv3", 13, "call_0"),
				modelTextEvent("a3", "inv3", 14, "a3"),
			},
			wantChosen: [][]string{{"q0"}, {"q1", "a1"}, {"q2", "c2", "r2", "a2"}, {"q3", "c3", "r3", "a3"}},
			wantRaw:    []string{"cO", "c1", "n1", "r1"},
		},
		{
			// c is already summarized, so r on another scope is not kept raw:
			// recovery restores only long-running calls, and a raw answer
			// with no call is dropped from the prompt.
			name: "response on another scope to an already summarized call",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				onScope(callEvent("c", "inv0", 2, "req_1"), "a@1", ""),
				onScope(compactionEvent("s0", 3, 2, 2, "summary of c"), "a@1", ""),
				responseEvent("r", "inv1", 4, "req_1"),
				modelTextEvent("a1", "inv1", 5, "a1"),
				textEvent("q2", "inv2", 6, "q2"),
				modelTextEvent("a2", "inv2", 7, "a2"),
			},
			wantChosen: [][]string{{"q0"}, {"r", "a1"}, {"q2", "a2"}},
		},
		{
			// cO is carried into c1's group and stays linked, through the
			// group that closed, to the surplus rX, though c1 and r1 are
			// already summarized.
			name: "surplus response after a group that carried a tied call",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("cO", "inv0", 2, "call_0"),
				onScope(modelTextEvent("nX", "inv0", 2, "x"), "fan.x", ""),
				textEvent("q1", "inv1", 3, "q1"),
				callEvent("c1", "inv1", 4, "call_0"),
				responseEvent("r1", "inv1", 5, "call_0"),
				compactionEvent("s1", 6, 4, 5, "summary of c1 and r1"),
				responseEvent("rX", "inv1", 7, "call_0"),
				modelTextEvent("a1", "inv1", 8, "a1"),
				textEvent("q2", "inv2", 9, "q2"),
				modelTextEvent("a2", "inv2", 10, "a2"),
			},
			wantChosen: [][]string{{"q0"}, {"q1", "a1"}, {"q2", "a2"}},
			wantRaw:    []string{"cO", "nX", "rX"},
		},
		{
			// cO is carried to r1 alone. r2 closes c1's group without it, so
			// the surplus rX is not linked to cO and is summarized while cO
			// stays raw: a known split, reached here with a summary the
			// runner did not write this way (e.g. a foreign or repaired
			// summary); with only the runner's own summaries the links
			// through r1 keep c1, c2, r2 and rX raw too.
			name: "surplus response after a two-call group that carried a tied call",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("cO", "inv0", 2, "call_0"),
				onScope(modelTextEvent("nX", "inv0", 2, "x"), "fan.x", ""),
				textEvent("q1", "inv1", 3, "q1"),
				callEvent("c1", "inv1", 4, "call_0"),
				callEvent("c2", "inv1", 5, "call_0"),
				responseEvent("r1", "inv1", 6, "call_0"),
				responseEvent("r2", "inv1", 7, "call_0"),
				compactionEvent("s1", 8, 4, 7, "summary of c1..r2"),
				responseEvent("rX", "inv1", 9, "call_0"),
				modelTextEvent("a1", "inv1", 10, "a1"),
				textEvent("q2", "inv2", 11, "q2"),
				modelTextEvent("a2", "inv2", 12, "a2"),
			},
			wantChosen: [][]string{{"q0"}, {"q1", "rX", "a1"}, {"q2", "a2"}},
			wantRaw:    []string{"cO", "nX"},
		},
		{
			// Only a long-running call waits for a later result. cA is not
			// one, so the surplus rX links to c2's group alone.
			name: "surplus response after a later group, earlier tied call not long-running",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("cA", "inv0", 2, "call_0"),
				onScope(modelTextEvent("nX", "inv0", 2, "x"), "fan.x", ""),
				responseEvent("pA", "inv0", 3, "call_0"),
				modelTextEvent("a0", "inv0", 4, "a0"),
				textEvent("q1", "inv1", 5, "q1"),
				callEvent("c2", "inv1", 6, "call_0"),
				responseEvent("r2", "inv1", 7, "call_0"),
				modelTextEvent("a1", "inv1", 8, "a1"),
				responseEvent("rX", "inv2", 9, "call_0"),
				modelTextEvent("a2", "inv2", 10, "a2"),
				textEvent("q3", "inv3", 11, "q3"),
				modelTextEvent("a3", "inv3", 12, "a3"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"q1", "c2", "r2", "a1"}, {"rX", "a2"}, {"q3", "a3"}},
			wantRaw:    []string{"cA", "nX", "pA"},
		},
		{
			// r, the final result, consumes c's wait. The documented
			// approximation then links the later surplus rY to c2's group
			// alone.
			name: "second surplus response after a long-running call's result",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				longRunning(callEvent("c", "inv0", 2, "call_0")),
				onScope(modelTextEvent("nX", "inv0", 2, "x"), "fan.x", ""),
				responseEvent("p", "inv0", 3, "call_0"),
				modelTextEvent("a0", "inv0", 4, "a0"),
				responseEvent("r", "inv1", 5, "call_0"),
				modelTextEvent("a1", "inv1", 6, "a1"),
				textEvent("q2", "inv2", 7, "q2"),
				callEvent("c2", "inv2", 8, "call_0"),
				responseEvent("r2", "inv2", 9, "call_0"),
				modelTextEvent("a2", "inv2", 10, "a2"),
				responseEvent("rY", "inv3", 11, "call_0"),
				modelTextEvent("a3", "inv3", 12, "a3"),
				textEvent("q4", "inv4", 13, "q4"),
				modelTextEvent("a4", "inv4", 14, "a4"),
			},
			wantChosen: [][]string{{"q0", "a0"}, {"a1"}, {"q2", "c2", "r2", "a2"}, {"rY", "a3"}, {"q4", "a4"}},
			wantRaw:    []string{"c", "nX", "p", "r"},
		},
		{
			// The documented exception: no response can be matched to a call
			// with no ID, so its response is summarized while it stays raw.
			name: "tied call with no ID",
			events: []*session.Event{
				textEvent("q0", "inv0", 1, "q0"),
				callEvent("c", "inv0", 2, ""),
				onScope(modelTextEvent("n0", "inv0", 2, "node"), "fan.node_a", ""),
				responseEvent("r", "inv0", 3, ""),
				modelTextEvent("a0", "inv0", 4, "a0"),
				textEvent("q1", "inv1", 5, "q1"),
				modelTextEvent("a1", "inv1", 6, "a1"),
			},
			wantChosen: [][]string{{"q0", "r", "a0"}, {"q1", "a1"}},
			wantRaw:    []string{"c", "n0"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			chosen, raw := compactPasses(t, tt.events, 1, 0, 8)
			if diff := cmp.Diff(tt.wantChosen, chosen); diff != "" {
				t.Errorf("windows across passes mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantRaw, raw); diff != "" {
				t.Errorf("events left raw mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
