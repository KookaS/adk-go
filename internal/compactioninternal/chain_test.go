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
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// tokens10 is a summary text the fold's estimate counts as exactly 10 tokens.
var tokens10 = strings.Repeat("x", 10*charsPerToken)

// inBranch sets ev's branch and returns it.
func inBranch(ev *session.Event, branch string) *session.Event {
	ev.Branch = branch
	return ev
}

// chainSession is two root summaries over two turns each, then a third turn
// nothing covers yet.
func chainSession() []*session.Event {
	return []*session.Event{
		textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 2, "a1"),
		compactionEvent("s1", 3, 1, 2, tokens10),
		textEvent("c", "inv2", 4, "q2"), modelTextEvent("d", "inv2", 5, "a2"),
		compactionEvent("s2", 6, 4, 5, tokens10),
		textEvent("e", "inv3", 7, "q3"), modelTextEvent("f", "inv3", 8, "a3"),
	}
}

func TestSlidingWindowFoldsChainOverBudget(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		budget     int
		wantWindow []string
	}{
		{name: "negative never folds", budget: -1, wantWindow: []string{"e", "f"}},
		{name: "zero always folds", budget: 0, wantWindow: []string{"s1", "s2", "e", "f"}},
		// The chain holds 20 tokens, so a budget of exactly 20 is not exceeded.
		{name: "chain at the budget stays", budget: 20, wantWindow: []string{"e", "f"}},
		{name: "chain over the budget folds", budget: 19, wantWindow: []string{"s1", "s2", "e", "f"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			events := chainSession()
			s := &fakeSummarizer{summary: "merged"}
			cfg := &compaction.Config{CompactionInterval: 1, MaxSummaryTokens: tc.budget, Summarizer: s}
			got, err := slidingWindowStored(t.Context(), cfg, &staticSession{events: events})
			if err != nil {
				t.Fatalf("SlidingWindow() error = %v", err)
			}
			if got == nil {
				t.Fatal("SlidingWindow() = nil, want a summary")
			}
			if diff := cmp.Diff([][]string{tc.wantWindow}, s.windows); diff != "" {
				t.Errorf("windows handed to the summarizer mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestFoldedSummaryReplacesTheWholeChain(t *testing.T) {
	t.Parallel()

	events := chainSession()
	cfg := &compaction.Config{CompactionInterval: 1, MaxSummaryTokens: 1, Summarizer: &fakeSummarizer{summary: "merged"}}
	merged, err := slidingWindowStored(t.Context(), cfg, &staticSession{events: events})
	if err != nil || merged == nil {
		t.Fatalf("SlidingWindow() = %v, %v; want a summary", merged, err)
	}
	merged.ID = "m"
	rng := merged.Actions.Compaction
	if !rng.StartTimestamp.Equal(at(1)) || !rng.EndTimestamp.Equal(at(8)) || len(rng.ExcludedEvents) != 0 {
		t.Errorf("merged record covers [%v, %v] with holes %v, want [%v, %v] with none",
			rng.StartTimestamp, rng.EndTimestamp, rng.ExcludedEvents, at(1), at(8))
	}

	out := Apply(append(events, merged))
	if diff := cmp.Diff([]string{"m"}, ids(out)); diff != "" {
		t.Errorf("prompt events mismatch (-want +got):\n%s", diff)
	}
	if got := LatestCompactionEvent(append(events, merged)); got == nil || got.ID != "m" {
		t.Errorf("LatestCompactionEvent() = %v, want the merged record", got)
	}
}

// TestFoldStaysInScopeAndKeepsHolesRaw: the merged range spans a sibling
// branch's turns. The sibling's summary is not rolled up, its covered turn
// stays covered by it, and a sibling turn nothing summarized stays raw.
func TestFoldStaysInScopeAndKeepsHolesRaw(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 2, "a1"),
		compactionEvent("s1", 3, 1, 2, tokens10),
		inBranch(textEvent("x", "invx", 4, "sibling, summarized"), "x"),
		inBranch(compactionEvent("sx", 5, 4, 4, tokens10), "x"),
		inBranch(textEvent("y", "invy", 6, "sibling, raw"), "y"),
		textEvent("c", "inv2", 7, "q2"), modelTextEvent("d", "inv2", 8, "a2"),
		compactionEvent("s2", 9, 7, 8, tokens10),
		textEvent("e", "inv3", 10, "q3"), modelTextEvent("f", "inv3", 11, "a3"),
	}
	window := []*session.Event{events[9], events[10]}

	folded := withFoldedChain(events, window, 1)
	if diff := cmp.Diff([]string{"s1", "s2", "e", "f"}, ids(folded)); diff != "" {
		t.Fatalf("folded window mismatch (-want +got):\n%s", diff)
	}

	merged, err := newSummaryEvent(folded, events, genai.NewContentFromText("merged", genai.RoleModel), nil)
	if err != nil {
		t.Fatalf("newSummaryEvent() error = %v", err)
	}
	merged.ID, merged.Timestamp = "m", at(12)
	if merged.Branch != "" || merged.IsolationScope != "" {
		t.Errorf("merged record is in branch %q scope %q, want the root scope", merged.Branch, merged.IsolationScope)
	}
	wantHoles := []session.EventRef{excl("invx", 4), excl("invy", 6)}
	if diff := cmp.Diff(wantHoles, merged.Actions.Compaction.ExcludedEvents); diff != "" {
		t.Errorf("holes mismatch (-want +got):\n%s", diff)
	}

	// The merged summary materializes where s1's first event sat, the sibling
	// summary where its turn sat, and the unsummarized sibling turn stays raw.
	out := Apply(append(events, merged))
	if diff := cmp.Diff([]string{"m", "sx", "y"}, ids(out)); diff != "" {
		t.Errorf("prompt events mismatch (-want +got):\n%s", diff)
	}
}

func TestFoldSeedsOnlyTheWindowsScope(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		compactionEvent("s1", 2, 1, 1, tokens10),
		inBranch(textEvent("x1", "invx", 3, "x1"), "x"),
		inBranch(compactionEvent("sx", 4, 3, 3, tokens10), "x"),
		inBranch(textEvent("x2", "invx2", 5, "x2"), "x"),
	}
	window := []*session.Event{events[4]}

	// sx alone holds 10 tokens, so a budget of 9 folds it, and s1, which is
	// in another scope, must not come along.
	if diff := cmp.Diff([]string{"sx", "x2"}, ids(withFoldedChain(events, window, 9))); diff != "" {
		t.Errorf("folded window mismatch (-want +got):\n%s", diff)
	}
	// Counting s1 too would put the scope over a budget of 10.
	if diff := cmp.Diff([]string{"x2"}, ids(withFoldedChain(events, window, 10))); diff != "" {
		t.Errorf("window mismatch at a budget the scope does not exceed (-want +got):\n%s", diff)
	}
}

// TestZeroBudgetFoldsSummariesTooShortToCount: a summary under four characters
// estimates as zero tokens, and a zero budget still rolls it up.
func TestZeroBudgetFoldsSummariesTooShortToCount(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		compactionEvent("s1", 2, 1, 1, "ok"),
		textEvent("b", "inv2", 3, "q2"),
	}
	window := events[2:]
	if diff := cmp.Diff([]string{"s1", "b"}, ids(withFoldedChain(events, window, 0))); diff != "" {
		t.Errorf("window mismatch (-want +got):\n%s", diff)
	}
}

func TestChainInScopeSkipsWhatAssemblySkips(t *testing.T) {
	t.Parallel()

	// Same range as wide and later, so subsumption does not remove it: only
	// its missing content keeps it out.
	contentless := compactionEvent("empty", 7, 1, 2, "")
	contentless.Actions.Compaction.CompactedContent = nil
	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"), textEvent("b", "inv1", 2, "q1b"),
		compactionEvent("narrow", 3, 1, 1, tokens10),
		compactionEvent("wide", 5, 1, 2, tokens10),
		// Later than wide, so only the inverted range keeps it out.
		compactionEvent("inverted", 6, 2, 1, tokens10),
		contentless,
	}
	if diff := cmp.Diff([]string{"wide"}, ids(chainInScope(events, "", ""))); diff != "" {
		t.Errorf("chainInScope() mismatch (-want +got):\n%s", diff)
	}
}

// TestFoldCarriesACorrectionsHoles: a repaired record and the original it
// corrects share a range, and the original happens to sit later in the stream,
// so it is the one assembly materializes. The straggler only the correction
// names must stay a hole of the merged record, or the merged record would
// span it with nothing describing it.
func TestFoldCarriesACorrectionsHoles(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		textEvent("h", "late", 2, "straggler"),
		modelTextEvent("b", "inv1", 3, "a1"),
		compactionEvent("corrected", 4, 1, 3, tokens10, excl("late", 2)),
		compactionEvent("original", 5, 1, 3, tokens10),
		textEvent("e", "inv2", 6, "q2"),
	}
	window := []*session.Event{events[5]}
	folded := withFoldedChain(events, window, 1)
	merged, err := newSummaryEvent(folded, events, genai.NewContentFromText("merged", genai.RoleModel), nil)
	if err != nil {
		t.Fatalf("newSummaryEvent() error = %v", err)
	}
	if diff := cmp.Diff([]session.EventRef{excl("late", 2)}, merged.Actions.Compaction.ExcludedEvents); diff != "" {
		t.Errorf("holes mismatch (-want +got):\n%s", diff)
	}
	merged.ID, merged.Timestamp = "m", at(7)
	out := ids(Apply(append(events, merged)))
	found := false
	for _, id := range out {
		found = found || id == "h"
	}
	if !found {
		t.Errorf("prompt events = %v, want the straggler h raw", out)
	}
}

// TestRolledUpSummaryWidensTheRecord: a window whose raw events all precede the
// end of the summary it rolls up still produces a record spanning that
// summary, so the old record is subsumed rather than materialized beside it.
func TestRolledUpSummaryWidensTheRecord(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		textEvent("c", "inv2", 4, "q2"), modelTextEvent("d", "inv2", 9, "a2"),
		compactionEvent("s", 10, 4, 9, tokens10),
	}
	window := []*session.Event{summarySeed(events[3], events[3].Actions.Compaction), events[0]}
	merged, err := newSummaryEvent(window, events, genai.NewContentFromText("merged", genai.RoleModel), nil)
	if err != nil {
		t.Fatalf("newSummaryEvent() error = %v", err)
	}
	rng := merged.Actions.Compaction
	if !rng.StartTimestamp.Equal(at(1)) || !rng.EndTimestamp.Equal(at(9)) {
		t.Errorf("record covers [%v, %v], want [%v, %v]", rng.StartTimestamp, rng.EndTimestamp, at(1), at(9))
	}
	merged.ID, merged.Timestamp = "m", at(11)
	if diff := cmp.Diff([]string{"m"}, ids(Apply(append(events, merged)))); diff != "" {
		t.Errorf("prompt events mismatch (-want +got):\n%s", diff)
	}
}
