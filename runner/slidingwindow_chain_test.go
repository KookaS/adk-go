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

package runner

import (
	"fmt"
	"strings"
	"testing"

	"google.golang.org/adk/v2/session/compaction"
)

// TestMaxSummaryTokensBoundsThePrompt runs a long session with interval 1,
// where without a bound each turn adds one 300-character summary to every
// later prompt.
func TestMaxSummaryTokensBoundsThePrompt(t *testing.T) {
	t.Parallel()

	const (
		turns       = 300
		summaryLen  = 300
		questionLen = 100
		budget      = 300 // tokens, 1,200 characters at four per token
	)
	m := &windowModel{replyLen: 100}
	s := &shapedSummarizer{size: summaryLen}
	r, svc := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 1, MaxSummaryTokens: budget, Summarizer: s})

	maxChars, maxSummaries := 0, 0
	for i := 1; i <= turns; i++ {
		if err := swTurn(t, r, "s", userText(i, questionLen, 0)); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
		maxChars = max(maxChars, m.last().chars)
		maxSummaries = max(maxSummaries, summariesIn(m.last()))
	}
	t.Logf("MaxSummaryTokens=%d over %d turns: max prompt %d chars, max summaries in a prompt %d, last prompt %d chars, summarizer calls %d, stored summaries %d",
		budget, turns, maxChars, maxSummaries, m.last().chars, s.callCount(), len(compactionEventsIn(getSession(t, svc, "u", "s"))))

	// The summaries may reach the budget plus one summary before they are
	// rolled up, and the prompt also carries the question being answered.
	if limit := budget*4 + summaryLen + questionLen; maxChars > limit {
		t.Errorf("max prompt = %d characters, want at most %d", maxChars, limit)
	}
	// A roll-up rides on the window being summarized anyway: one call per
	// turn at interval 1, exactly as without a budget.
	if got := s.callCount(); got != turns {
		t.Errorf("summarizer calls = %d, want %d", got, turns)
	}
}

// TestMaxSummaryTokensAvoidsOverflow uses the window at which an unbounded
// chain overflows on turn 11 and never recovers.
func TestMaxSummaryTokensAvoidsOverflow(t *testing.T) {
	t.Parallel()

	m := &windowModel{limit: 3000, replyLen: 50}
	s := &shapedSummarizer{size: 300}
	r, _ := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 1, MaxSummaryTokens: 500, Summarizer: s})

	for i := 1; i <= 40; i++ {
		if err := swTurn(t, r, "s", userText(i, 50, 0)); err != nil {
			t.Fatalf("turn %d: %v (prompt %d characters against a window of %d)", i, err, m.last().chars, m.limit)
		}
	}
}

// TestMaxSummaryTokensCarriesFactsThroughRollUps plants a fact every fifth
// turn. A summarizer that copies facts forward keeps every one of them in the
// prompt across many roll-ups, so the fold hands the rolled-up summaries to the
// summarizer rather than dropping them.
func TestMaxSummaryTokensCarriesFactsThroughRollUps(t *testing.T) {
	t.Parallel()

	const turns = 100
	m := &windowModel{replyLen: 50}
	s := &shapedSummarizer{size: 200, keepFacts: turns}
	r, _ := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 2, MaxSummaryTokens: 100, Summarizer: s})

	for i := 1; i <= turns; i++ {
		if err := swTurn(t, r, "s", userText(i, 50, 5)); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
	}
	prompt := strings.Join(m.last().contents, "\n")
	var missing []string
	for i := 5; i <= turns; i += 5 {
		if fact := fmt.Sprintf("FACT-%d ", i); !strings.Contains(prompt, fact) {
			missing = append(missing, fact)
		}
	}
	if len(missing) > 0 {
		t.Errorf("last prompt is missing %d planted facts: %v", len(missing), missing)
	}
	if got := summariesIn(m.last()); got > 3 {
		t.Errorf("last prompt carries %d summaries, want the chain rolled up", got)
	}
}

// TestZeroMaxSummaryTokensKeepsOneRollingSummary pins the default: every
// sliding-window compaction rolls up the summary before it.
func TestZeroMaxSummaryTokensKeepsOneRollingSummary(t *testing.T) {
	t.Parallel()

	m := &windowModel{replyLen: 50}
	s := &shapedSummarizer{size: 100}
	r, _ := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 1, Summarizer: s})

	const turns = 6
	for i := 1; i <= turns; i++ {
		if err := swTurn(t, r, "s", userText(i, 50, 0)); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
	}
	if got := summariesIn(m.last()); got != 1 {
		t.Errorf("last prompt carries %d summaries, want 1", got)
	}
	for i, w := range s.windows[1:] {
		if strings.Count(w, summaryMarker) != 1 {
			t.Errorf("window %d handed %d earlier summaries to the summarizer, want the previous one", i+2, strings.Count(w, summaryMarker))
		}
	}
}

// TestNegativeMaxSummaryTokensKeepsTheChain pins the opt-out: sliding-window
// summaries are never rolled up, as before the option existed.
func TestNegativeMaxSummaryTokensKeepsTheChain(t *testing.T) {
	t.Parallel()

	m := &windowModel{replyLen: 50}
	s := &shapedSummarizer{size: 100}
	r, _ := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 1, MaxSummaryTokens: -1, Summarizer: s})

	const turns = 6
	for i := 1; i <= turns; i++ {
		if err := swTurn(t, r, "s", userText(i, 50, 0)); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
	}
	if got, want := summariesIn(m.last()), turns-1; got != want {
		t.Errorf("last prompt carries %d summaries, want %d, one per earlier turn", got, want)
	}
	for i, w := range s.windows {
		if strings.Contains(w, summaryMarker) {
			t.Errorf("window %d handed an earlier summary to the summarizer; want none rolled up", i+1)
		}
	}
}
