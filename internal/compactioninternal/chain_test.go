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
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/transcriptfit"
	"google.golang.org/adk/v2/model"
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

// TestRollUpThroughLLMSummarizerKeepsTheWholeSeed: the merged record replaces
// the summary it rolls up, so the default LLMSummarizer has to hand the model
// that summary whole. The fact at the end of a summary longer than the default
// 2,000-character MaxToolContentChars reaches the model.
func TestRollUpThroughLLMSummarizerKeepsTheWholeSeed(t *testing.T) {
	t.Parallel()

	const fact = "TAIL_FACT"
	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 2, "a1"),
		compactionEvent("s1", 3, 1, 2, strings.Repeat("a", 2500)+fact),
		textEvent("c", "inv2", 4, "q2"), modelTextEvent("d", "inv2", 5, "a2"),
	}
	m := &fakeModel{responses: []*model.LLMResponse{{Content: genai.NewContentFromText("merged", genai.RoleModel)}}}
	s, err := compaction.NewLLMSummarizer(compaction.LLMSummarizerConfig{Model: m})
	if err != nil {
		t.Fatalf("NewLLMSummarizer() error = %v", err)
	}
	cfg := &compaction.Config{CompactionInterval: 1, MaxSummaryTokens: 1, Summarizer: s}
	merged, err := slidingWindowStored(t.Context(), cfg, &staticSession{events: events})
	if err != nil || merged == nil {
		t.Fatalf("SlidingWindow() = %v, %v; want a summary", merged, err)
	}
	merged.ID = "m"
	if diff := cmp.Diff([]string{"m"}, ids(Apply(append(events, merged)))); diff != "" {
		t.Fatalf("prompt events mismatch, want the roll-up to replace s1 (-want +got):\n%s", diff)
	}
	if got := sentText(m); !strings.Contains(got, fact) {
		t.Errorf("summarizer request (%d chars) lacks the end of the rolled-up summary", len(got))
	}
}

// TestRollUpLLMSummarizerWouldRefuseIsSkipped: a summary the default
// LLMSummarizer renders whole leaves the window no room under
// MaxTranscriptChars. Rolling it up was refused, and every later window was
// seeded with the same summary and refused again, so the sliding window
// stopped for good while raw events piled up. The window is summarized alone
// instead, and the summary stays in the prompt beside the new record. That
// holds for an LLMSummarizer behind a decorator or embedded in another type,
// as long as its refusal reaches SlidingWindow through errors.Is.
func TestRollUpLLMSummarizerWouldRefuseIsSkipped(t *testing.T) {
	t.Parallel()

	const fact = "TAIL_FACT"
	tests := []struct {
		name string
		// seed is the text of the summary a roll-up would carry.
		seed string
		// turn is the text of each new turn in the window.
		turn string
		wrap func(*compaction.LLMSummarizer) compaction.Summarizer
		// wantRefused marks a Summarizer that hides the refusal, so nothing
		// tells SlidingWindow to retry.
		wantRefused bool
	}{
		{
			name: "bare",
			seed: strings.Repeat("a", 1500) + fact,
			turn: "q",
			wrap: func(s *compaction.LLMSummarizer) compaction.Summarizer { return s },
		},
		{
			name: "embedded",
			seed: strings.Repeat("a", 1500) + fact,
			turn: "q",
			wrap: func(s *compaction.LLMSummarizer) compaction.Summarizer { return embeddedSummarizer{s} },
		},
		{
			name: "decorator forwarding the error",
			seed: strings.Repeat("a", 1500) + fact,
			turn: "q",
			wrap: func(s *compaction.LLMSummarizer) compaction.Summarizer { return decoratedSummarizer{s, false} },
		},
		{
			name: "decorator wrapping the error",
			seed: strings.Repeat("a", 1500) + fact,
			turn: "q",
			wrap: func(s *compaction.LLMSummarizer) compaction.Summarizer { return decoratedSummarizer{s, true} },
		},
		{
			// Under the limit alone, the summary leaves the other parts too
			// little room each for even their author label, so the shrink pass
			// cannot rescue the roll-up.
			name: "summary fits alone but not beside the shrunk turns",
			seed: strings.Repeat("a", 975) + fact,
			turn: strings.Repeat("t", 300),
			wrap: func(s *compaction.LLMSummarizer) compaction.Summarizer { return s },
		},
		{
			name:        "decorator hiding the refusal",
			seed:        strings.Repeat("a", 1500) + fact,
			turn:        "q",
			wrap:        func(s *compaction.LLMSummarizer) compaction.Summarizer { return opaqueSummarizer{s} },
			wantRefused: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			events := []*session.Event{
				textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 2, "a1"),
				compactionEvent("s1", 3, 1, 2, tc.seed),
				textEvent("c", "inv2", 4, tc.turn), modelTextEvent("d", "inv2", 5, tc.turn),
			}
			m := &fakeModel{responses: []*model.LLMResponse{{Content: genai.NewContentFromText("merged", genai.RoleModel)}}}
			s, err := compaction.NewLLMSummarizer(compaction.LLMSummarizerConfig{Model: m, MaxTranscriptChars: 1000})
			if err != nil {
				t.Fatalf("NewLLMSummarizer() error = %v", err)
			}
			cfg := &compaction.Config{CompactionInterval: 1, MaxSummaryTokens: 1, Summarizer: tc.wrap(s)}
			merged, err := slidingWindowStored(t.Context(), cfg, &staticSession{events: events})
			if tc.wantRefused {
				if err == nil || merged != nil {
					t.Fatalf("SlidingWindow() = %v, %v; want the roll-up refused", merged, err)
				}
				return
			}
			if err != nil || merged == nil {
				t.Fatalf("SlidingWindow() = %v, %v; want a summary of the window alone", merged, err)
			}
			if got := sentText(m); strings.Contains(got, fact) || !strings.Contains(got, tc.turn) {
				t.Errorf("summarizer request (%d chars) holds the summary or lacks the new turns, want the window alone", len(got))
			}
			merged.ID = "m"
			if diff := cmp.Diff([]string{"s1", "m"}, ids(Apply(append(events, merged)))); diff != "" {
				t.Errorf("prompt events mismatch, want s1 kept beside the new record (-want +got):\n%s", diff)
			}
		})
	}
}

// embeddedSummarizer embeds an LLMSummarizer, inheriting its SummarizeEvents.
type embeddedSummarizer struct{ *compaction.LLMSummarizer }

// decoratedSummarizer forwards to an inner Summarizer the way a metrics or
// logging decorator does, returning its error as is or wrapped with %w.
type decoratedSummarizer struct {
	inner compaction.Summarizer
	wrap  bool
}

func (d decoratedSummarizer) SummarizeEvents(ctx context.Context, events []*session.Event) (compaction.SummarizeResult, error) {
	res, err := d.inner.SummarizeEvents(ctx, events)
	if err != nil && d.wrap {
		err = fmt.Errorf("decorated: %w", err)
	}
	return res, err
}

// opaqueSummarizer forwards to an inner Summarizer but replaces its error with
// one that wraps nothing.
type opaqueSummarizer struct{ inner compaction.Summarizer }

func (o opaqueSummarizer) SummarizeEvents(ctx context.Context, events []*session.Event) (compaction.SummarizeResult, error) {
	res, err := o.inner.SummarizeEvents(ctx, events)
	if err != nil {
		err = errors.New(err.Error())
	}
	return res, err
}

// TestRefusedRollUpRetriesOnceWithTheWindowAlone pins what triggers the retry
// and that it is bounded: only a refusal that wraps transcriptfit.ErrTooLarge,
// only for a window that rolled summaries up, and only once.
func TestRefusedRollUpRetriesOnceWithTheWindowAlone(t *testing.T) {
	t.Parallel()

	tooLarge := fmt.Errorf("%w: test refusal", transcriptfit.ErrTooLarge)
	tests := []struct {
		name        string
		budget      int
		err         error
		wantWindows [][]string
	}{
		{
			name:        "refused roll-up and refused window alone",
			budget:      1,
			err:         tooLarge,
			wantWindows: [][]string{{"s1", "s2", "e", "f"}, {"e", "f"}},
		},
		{
			name:        "refused window that rolled nothing up",
			budget:      -1,
			err:         tooLarge,
			wantWindows: [][]string{{"e", "f"}},
		},
		{
			name:        "roll-up failing for another reason",
			budget:      1,
			err:         errors.New("boom"),
			wantWindows: [][]string{{"s1", "s2", "e", "f"}},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			s := &fakeSummarizer{err: tc.err}
			cfg := &compaction.Config{CompactionInterval: 1, MaxSummaryTokens: tc.budget, Summarizer: s}
			got, err := slidingWindowStored(t.Context(), cfg, &staticSession{events: chainSession()})
			if !errors.Is(err, tc.err) || got != nil {
				t.Errorf("SlidingWindow() = %v, %v; want nil, %v", got, err, tc.err)
			}
			if diff := cmp.Diff(tc.wantWindows, s.windows); diff != "" {
				t.Errorf("windows handed to the summarizer mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestRefusedRollUpWithOverlap: after a refused roll-up, the window summarized
// alone replaces the summary only when its overlap re-reads that summary's
// whole range.
func TestRefusedRollUpWithOverlap(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		overlap int
		want    []string
	}{
		{name: "overlap re-reads part of the range", overlap: 1, want: []string{"s1", "m"}},
		{name: "overlap re-reads the whole range", overlap: 2, want: []string{"m"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			events := []*session.Event{
				textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 2, "a1"),
				textEvent("c", "inv2", 3, "q2"), modelTextEvent("d", "inv2", 4, "a2"),
				compactionEvent("s1", 5, 1, 4, strings.Repeat("a", 1500)),
				textEvent("e", "inv3", 6, "q3"), modelTextEvent("f", "inv3", 7, "a3"),
				textEvent("g", "inv4", 8, "q4"), modelTextEvent("h", "inv4", 9, "a4"),
			}
			m := &fakeModel{responses: []*model.LLMResponse{{Content: genai.NewContentFromText("merged", genai.RoleModel)}}}
			s, err := compaction.NewLLMSummarizer(compaction.LLMSummarizerConfig{Model: m, MaxTranscriptChars: 1000})
			if err != nil {
				t.Fatalf("NewLLMSummarizer() error = %v", err)
			}
			cfg := &compaction.Config{CompactionInterval: 2, OverlapSize: tc.overlap, MaxSummaryTokens: 1, Summarizer: s}
			merged, err := slidingWindowStored(t.Context(), cfg, &staticSession{events: events})
			if err != nil || merged == nil {
				t.Fatalf("SlidingWindow() = %v, %v; want a summary of the window alone", merged, err)
			}
			merged.ID = "m"
			if diff := cmp.Diff(tc.want, ids(Apply(append(events, merged)))); diff != "" {
				t.Errorf("prompt events mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// sentText concatenates the text of every request m received.
func sentText(m *fakeModel) string {
	var b strings.Builder
	for _, req := range m.requests {
		for _, c := range req.Contents {
			for _, p := range c.Parts {
				b.WriteString(p.Text)
			}
		}
	}
	return b.String()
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

	tests := []struct {
		name    string
		toScope func(*session.Event) *session.Event
	}{
		{name: "branch", toScope: func(ev *session.Event) *session.Event { return inBranch(ev, "x") }},
		{name: "isolation scope", toScope: func(ev *session.Event) *session.Event {
			ev.IsolationScope = "iso"
			return ev
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			events := []*session.Event{
				textEvent("a", "inv1", 1, "q1"),
				compactionEvent("s1", 2, 1, 1, tokens10),
				tc.toScope(textEvent("x1", "invx", 3, "x1")),
				tc.toScope(compactionEvent("sx", 4, 3, 3, tokens10)),
				tc.toScope(textEvent("x2", "invx2", 5, "x2")),
			}
			window := []*session.Event{events[4]}

			// sx alone holds 10 tokens, so a budget of 9 folds it, and s1,
			// which is in another scope, must not come along.
			if diff := cmp.Diff([]string{"sx", "x2"}, ids(withFoldedChain(events, window, 9))); diff != "" {
				t.Errorf("folded window mismatch (-want +got):\n%s", diff)
			}
			// Counting s1 too would put the scope over a budget of 10.
			if diff := cmp.Diff([]string{"x2"}, ids(withFoldedChain(events, window, 10))); diff != "" {
				t.Errorf("window mismatch at a budget the scope does not exceed (-want +got):\n%s", diff)
			}
		})
	}
}

// TestFoldRollsUpAMemberAnotherScopesRecordSpans: a later record in a sibling
// branch or another isolation scope spans s1's range, so judged across the
// whole session it subsumes s1. The window's prompt never applies that record,
// so s1 is still there and must fold with the rest of the chain.
func TestFoldRollsUpAMemberAnotherScopesRecordSpans(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		// own places the chain's events, other places sx outside their view.
		// The root branch sees every branch, so the sibling case runs the
		// chain on a branch of its own.
		own, other func(*session.Event) *session.Event
	}{
		{
			name:  "sibling branch",
			own:   func(ev *session.Event) *session.Event { return inBranch(ev, "root.A") },
			other: func(ev *session.Event) *session.Event { return inBranch(ev, "root.B") },
		},
		{
			name: "isolation scope",
			own:  func(ev *session.Event) *session.Event { return ev },
			other: func(ev *session.Event) *session.Event {
				ev.IsolationScope = "iso"
				return ev
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			events := []*session.Event{
				tc.own(textEvent("a", "inv1", 1, "q1")), tc.own(modelTextEvent("b", "inv1", 2, "a1")),
				tc.own(compactionEvent("s1", 3, 1, 2, tokens10)),
				tc.other(compactionEvent("sx", 4, 1, 2, tokens10)),
				tc.own(textEvent("c", "inv2", 5, "q2")), tc.own(modelTextEvent("d", "inv2", 6, "a2")),
				tc.own(compactionEvent("s2", 7, 5, 6, tokens10)),
				tc.own(textEvent("e", "inv3", 8, "q3")), tc.own(modelTextEvent("f", "inv3", 9, "a3")),
			}
			window := []*session.Event{events[7], events[8]}
			if diff := cmp.Diff([]string{"s1", "s2", "e", "f"}, ids(withFoldedChain(events, window, 1))); diff != "" {
				t.Errorf("folded window mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestZeroBudgetWithNothingToRollUpKeepsTheWindow: overlap pulls back a and b,
// which s1 covers, but s1 cannot be rolled up because the straggler E is
// stamped inside its range and stored after it. With no seed to stand in for a
// and b, the window comes back whole, at the default budget as at a positive
// one, rather than losing its overlap.
func TestZeroBudgetWithNothingToRollUpKeepsTheWindow(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 3, "a1"),
		compactionEvent("s1", 4, 1, 3, tokens10),
		textEvent("c", "inv2", 5, "q2"), modelTextEvent("d", "inv2", 6, "a2"),
		textEvent("E", "late", 2, "straggler"),
	}
	window := []*session.Event{events[0], events[1], events[3], events[4]}
	for _, budget := range []int{0, 1} {
		if diff := cmp.Diff([]string{"a", "b", "c", "d"}, ids(withFoldedChain(events, window, budget))); diff != "" {
			t.Errorf("withFoldedChain(budget %d) mismatch (-want +got):\n%s", budget, diff)
		}
	}
}

// TestRolledUpRecordNamesNoOtherIsolationScopeEvent: the merged range spans a
// task's events, which live in an isolation scope of their own. No prompt
// applies the root scope's record to them, so it names none of them as holes,
// and each scope's prompt still shows every one of its events, raw or
// summarized.
func TestRolledUpRecordNamesNoOtherIsolationScopeEvent(t *testing.T) {
	t.Parallel()

	inTask := func(ev *session.Event) *session.Event {
		ev.IsolationScope = "task"
		return ev
	}
	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 2, "a1"),
		compactionEvent("s1", 3, 1, 2, tokens10),
		inTask(textEvent("x", "invx", 4, "task, summarized")),
		inTask(compactionEvent("sx", 5, 4, 4, tokens10)),
		inTask(textEvent("y", "invy", 6, "task, raw")),
		textEvent("c", "inv2", 7, "q2"), modelTextEvent("d", "inv2", 8, "a2"),
	}
	window := []*session.Event{events[6], events[7]}
	folded := withFoldedChain(events, window, 0)
	if diff := cmp.Diff([]string{"s1", "c", "d"}, ids(folded)); diff != "" {
		t.Fatalf("folded window mismatch (-want +got):\n%s", diff)
	}
	merged, err := newSummaryEvent(folded, events, genai.NewContentFromText("merged", genai.RoleModel), nil)
	if err != nil {
		t.Fatalf("newSummaryEvent() error = %v", err)
	}
	merged.ID, merged.Timestamp = "m", at(9)
	if holes := merged.Actions.Compaction.ExcludedEvents; len(holes) != 0 {
		t.Errorf("merged record names %d holes, want none", len(holes))
	}

	all := append(events, merged)
	for _, tc := range []struct {
		scope TurnScope
		want  []string
	}{
		{scope: TurnScope{}, want: []string{"m"}},
		{scope: TurnScope{IsolationScope: "task"}, want: []string{"sx", "y"}},
	} {
		if diff := cmp.Diff(tc.want, ids(Apply(visibleTo(tc.scope, all)))); diff != "" {
			t.Errorf("prompt of isolation scope %q mismatch (-want +got):\n%s", tc.scope.IsolationScope, diff)
		}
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

func TestFoldSkipsWhatAssemblySkips(t *testing.T) {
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
		textEvent("c", "inv2", 8, "q2"),
	}
	window := []*session.Event{events[6]}
	if diff := cmp.Diff([]string{"wide", "c"}, ids(withFoldedChain(events, window, 1))); diff != "" {
		t.Errorf("folded window mismatch (-want +got):\n%s", diff)
	}
}

// TestFoldLeavesACorrectedRangeWithSplitHolesOut: a repaired record and the
// original it corrects share a range, and the straggler only the correction
// names is a hole assembly honors. Neither the stored nor the folded range
// lets a new record subsume the original safely, so it is not folded, and the
// straggler stays raw.
func TestFoldLeavesACorrectedRangeWithSplitHolesOut(t *testing.T) {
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
	if diff := cmp.Diff([]string{"e"}, ids(folded)); diff != "" {
		t.Fatalf("folded window mismatch (-want +got):\n%s", diff)
	}
	merged, err := newSummaryEvent(folded, events, genai.NewContentFromText("merged", genai.RoleModel), nil)
	if err != nil {
		t.Fatalf("newSummaryEvent() error = %v", err)
	}
	merged.ID, merged.Timestamp = "m", at(7)
	if diff := cmp.Diff([]string{"original", "h", "m"}, ids(Apply(append(events, merged)))); diff != "" {
		t.Errorf("prompt events mismatch (-want +got):\n%s", diff)
	}
}

// TestFoldLeavesAMemberOverAStraggler: an event stored after a summary but
// stamped inside its range is raw in the prompt, since a record covers only
// what precedes it. Folding that summary would let the new record cover the
// event with nothing describing it. Unless the window summarizes the event, the
// summary stays out of the fold and out of the token count, and the event
// stays in the prompt.
func TestFoldLeavesAMemberOverAStraggler(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		events     func() []*session.Event
		budget     int
		wantWindow []string
		wantPrompt []string
	}{
		{
			name: "straggler outside the window",
			events: func() []*session.Event {
				return []*session.Event{
					textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 3, "a1"),
					compactionEvent("s1", 4, 1, 3, tokens10),
					textEvent("c", "inv2", 5, "q2"), modelTextEvent("d", "inv2", 6, "a2"),
					textEvent("E", "late", 2, "straggler"),
				}
			},
			budget:     1,
			wantWindow: []string{"c", "d"},
			wantPrompt: []string{"s1", "m", "E"},
		},
		{
			name:       "straggler in a sibling branch, the rest of the chain folds",
			events:     siblingStragglerSession,
			budget:     5,
			wantWindow: []string{"s2", "e", "f"},
			wantPrompt: []string{"s1", "m", "sx"},
		},
		{
			// s2 alone holds 10 tokens. Counting s1, which this fold cannot
			// remove, would put the chain at 20 and fold for nothing.
			name:       "member left out is not counted",
			events:     siblingStragglerSession,
			budget:     15,
			wantWindow: []string{"e", "f"},
			wantPrompt: []string{"s1", "s2", "sx", "m"},
		},
		{
			name: "straggler inside the window folds with its member",
			events: func() []*session.Event {
				return []*session.Event{
					textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 3, "a1"),
					compactionEvent("s1", 4, 1, 3, tokens10),
					textEvent("c", "inv2", 5, "q2"), modelTextEvent("d", "inv2", 6, "a2"),
					compactionEvent("s2", 7, 5, 6, tokens10),
					textEvent("E", "late", 2, "straggler"),
					textEvent("e", "inv3", 8, "q3"), modelTextEvent("f", "inv3", 9, "a3"),
				}
			},
			budget:     5,
			wantWindow: []string{"s1", "s2", "E"},
			wantPrompt: []string{"m", "e", "f"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			events := tc.events()
			s := &fakeSummarizer{summary: "merged"}
			cfg := &compaction.Config{CompactionInterval: 1, MaxSummaryTokens: tc.budget, Summarizer: s}
			merged, err := slidingWindowStored(t.Context(), cfg, &staticSession{events: events})
			if err != nil || merged == nil {
				t.Fatalf("SlidingWindow() = %v, %v; want a summary", merged, err)
			}
			if diff := cmp.Diff([][]string{tc.wantWindow}, s.windows); diff != "" {
				t.Errorf("windows handed to the summarizer mismatch (-want +got):\n%s", diff)
			}
			merged.ID = "m"
			if diff := cmp.Diff(tc.wantPrompt, ids(Apply(append(events, merged)))); diff != "" {
				t.Errorf("prompt events mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// siblingStragglerSession is a root chain s1, s2 and a sibling branch's turn
// stamped inside s1's range but stored after it, summarized by its own branch.
func siblingStragglerSession() []*session.Event {
	return []*session.Event{
		textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 3, "a1"),
		compactionEvent("s1", 4, 1, 3, tokens10),
		textEvent("c", "inv2", 5, "q2"), modelTextEvent("d", "inv2", 6, "a2"),
		compactionEvent("s2", 7, 5, 6, tokens10),
		inBranch(textEvent("E", "invx", 2, "sibling"), "x"),
		inBranch(compactionEvent("sx", 8, 2, 2, tokens10), "x"),
		textEvent("e", "inv3", 9, "q3"), modelTextEvent("f", "inv3", 10, "a3"),
	}
}

// TestFoldAgreesWithTheWindowsPrompt pins that the fold reads the record set
// prompt assembly applies for the window's branch and isolation scope: every
// seed it adds is a summary that prompt shows, and every raw event in the
// folded window is raw there, so nothing reaches the summarizer twice.
//
// Each case has a record the window's scope cannot see that, read by one path
// and not another, makes them disagree about which records survive.
func TestFoldAgreesWithTheWindowsPrompt(t *testing.T) {
	t.Parallel()

	inB := func(ev *session.Event) *session.Event {
		ev.IsolationScope = "task-b"
		return ev
	}
	tests := []struct {
		name    string
		events  []*session.Event
		overlap int
		want    []string
	}{
		{
			// Overlap pulls inv2 back although s2 covers it. Folding s2 and
			// keeping c and d raw would summarize them twice.
			name:    "overlap pulls back what a seed covers",
			events:  chainSession(),
			overlap: 1,
			want:    []string{"s1", "s2", "e", "f"},
		},
		{
			// SB has the same range as SA. Read across the session it displaces
			// SA, its holes leave a1 and a2 uncovered, and the window offers a1
			// raw while the seed SA already stands in for it.
			name:   "sibling branch record with holes",
			events: siblingRecordEvents(),
			want:   []string{"SA", "a3", "a4"},
		},
		{
			// X summarizes a1 and a2 for the child branch, whose records
			// root.A's prompt does not apply, so they are raw there and the
			// fold summarizes them beside S0.
			name: "child branch record",
			events: []*session.Event{
				inBranch(textEvent("a0", "invA0", 1, "A zero"), "root.A"),
				inBranch(compactionEvent("S0", 2, 1, 1, "summary of A zero"), "root.A"),
				inBranch(textEvent("a1", "invA1", 3, "A one"), "root.A"),
				inBranch(modelTextEvent("a2", "invA1", 4, "A two"), "root.A"),
				inBranch(compactionEvent("X", 5, 3, 4, "child summary"), "root.A.x"),
				inBranch(textEvent("a3", "invA2", 6, "A three"), "root.A"),
				inBranch(modelTextEvent("a4", "invA2", 7, "A four"), "root.A"),
			},
			want: []string{"S0", "a1", "a2"},
		},
		{
			// Another scope's record spans rb's range and would subsume it.
			name: "another scope's record spans the window's record",
			events: []*session.Event{
				inB(textEvent("x", "inv-x", 2, "task-b event")),
				inB(compactionEvent("rb", 3, 2, 2, "task-b summary")),
				textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 4, "a1"),
				compactionEvent("wide", 5, 1, 4, "summary one"),
				inB(textEvent("b1", "invB1", 6, "B one")), inB(modelTextEvent("b2", "invB1", 7, "B two")),
			},
			want: []string{"rb", "b1", "b2"},
		},
		{
			// Another scope's record with the same range and summary would be
			// grouped with rb as its correction.
			name: "another scope's record reads as a correction",
			events: []*session.Event{
				compactionEvent("u", 3, 1, 3, "same summary"),
				inB(textEvent("x", "inv-x", 2, "task-b event")),
				inB(compactionEvent("rb", 4, 1, 3, "same summary")),
				inB(textEvent("b1", "invB1", 5, "B one")), inB(modelTextEvent("b2", "invB1", 6, "B two")),
			},
			want: []string{"rb", "b1", "b2"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			window := selectSlidingWindow(tc.events, 1, tc.overlap)
			if len(window) == 0 {
				t.Fatal("selectSlidingWindow() = nil, want a window")
			}
			folded := withFoldedChain(tc.events, window, 1)
			scope := TurnScope{Branch: window[0].Branch, IsolationScope: window[0].IsolationScope}
			prompt := Apply(visibleTo(scope, tc.events))
			for _, ev := range folded {
				if !slices.ContainsFunc(prompt, func(p *session.Event) bool { return p.ID == ev.ID }) {
					t.Errorf("folded window %v holds %s, which the window's prompt %v does not show", ids(folded), ev.ID, ids(prompt))
				}
			}
			if diff := cmp.Diff(tc.want, ids(folded)); diff != "" {
				t.Errorf("folded window (-want +got):\n%s", diff)
			}
		})
	}
}
