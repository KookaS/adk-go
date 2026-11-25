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
	"context"
	"errors"
	"fmt"
	"iter"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// The tests in this file probe the sliding-window strategy for the ways it can
// break. Each asserts the behavior a user would want, and logs the numbers it
// measured, so a failure reads as a confirmed issue and a pass as a case that
// does not reproduce.

// TestSWEdgeStuckAfterOverflow: once the summaries alone outgrow the model's
// window, every turn fails, and a failed turn skips compaction, so nothing ever
// shrinks the prompt again.
func TestSWEdgeStuckAfterOverflow(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	m := &windowModel{limit: 3000, replyLen: 50}
	s := &shapedSummarizer{size: 300}
	r, svc := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 1, Summarizer: s})

	const turns = 40
	firstFail, failures := -1, 0
	callsAtFirstFail, storedAtFirstFail := 0, 0
	for i := 1; i <= turns; i++ {
		err := swTurn(t, r, "s", userText(i, 50, 0))
		if err != nil && !errors.Is(err, errFakeContextTooLong) {
			t.Fatalf("turn %d: unexpected error: %v", i, err)
		}
		if err == nil {
			continue
		}
		failures++
		if firstFail < 0 {
			firstFail = i
			callsAtFirstFail = s.callCount()
			storedAtFirstFail = len(compactionEventsIn(getSession(t, svc, "u", "s")))
		}
	}
	stored := len(compactionEventsIn(getSession(t, svc, "u", "s")))
	t.Logf("window=%d chars, summary=%d chars, interval=1: first overflow at turn %d; %d of the %d turns from then on failed; summarizer calls %d -> %d, stored summaries %d -> %d",
		m.limit, s.size, firstFail, failures, turns-firstFail+1, callsAtFirstFail, s.callCount(), storedAtFirstFail, stored)

	if firstFail > 0 && failures == turns-firstFail+1 {
		t.Errorf("the session never recovered: every one of the %d turns after the first overflow (turn %d) failed, and no compaction ran in between",
			failures, firstFail)
	}
}

// TestSWEdgeOversizedTurnNeverRecovers: one turn too large for the window
// fails, a failed turn is not compacted, and its raw content is in every later
// prompt, so the session stays stuck although a summary of that turn would fit.
// Nothing retries after compacting on a context-overflow error.
func TestSWEdgeOversizedTurnNeverRecovers(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	m := &windowModel{limit: 3000, replyLen: 50}
	s := &shapedSummarizer{size: 300}
	r, svc := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 1, Summarizer: s})

	const turns = 12
	failed := 0
	for i := 1; i <= turns; i++ {
		text := userText(i, 50, 0)
		if i == 3 {
			text = userText(i, 2800, 0) // a pasted document: fits alone, not with history
		}
		err := swTurn(t, r, "s", text)
		if err != nil && !errors.Is(err, errFakeContextTooLong) {
			t.Fatalf("turn %d: unexpected error: %v", i, err)
		}
		if err != nil {
			failed++
		}
	}
	t.Logf("window=%d chars, one 2,800-char turn at turn 3: %d of %d turns failed; summarizer calls %d; stored summaries %d",
		m.limit, failed, turns, s.callCount(), len(compactionEventsIn(getSession(t, svc, "u", "s"))))
	if failed == turns-2 {
		t.Errorf("every turn from the oversized one on failed (%d of %d); a 300-char summary of it would have fit", failed, turns)
	}
}

// TestSWEdgeChainGrowsWithoutBound: summaries are never re-summarized, so the
// prompt grows by one summary per interval for the life of the session.
func TestSWEdgeChainGrowsWithoutBound(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	m := &windowModel{replyLen: 100}
	s := &shapedSummarizer{size: 300}
	r, _ := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 1, Summarizer: s})

	const turns = 300
	sizes := map[int]int{}
	for i := 1; i <= turns; i++ {
		if err := swTurn(t, r, "s", userText(i, 100, 0)); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
		sizes[i] = m.last().chars
	}
	perTurn := float64(sizes[turns]-sizes[100]) / float64(turns-100)
	t.Logf("prompt chars at turn 10/100/300: %d/%d/%d; growth %.0f chars per turn; summaries in last prompt: %d",
		sizes[10], sizes[100], sizes[turns], perTurn, summariesIn(m.last()))

	if sizes[turns] > 2*sizes[100] {
		t.Errorf("prompt grew from %d characters at turn 100 to %d at turn %d: sliding window does not bound it", sizes[100], sizes[turns], turns)
	}
}

// TestSWEdgeOverlapRepeatsTurns: with OverlapSize > 0 the overlapped turn is
// described by two summaries, and both reach the prompt. Documented on
// compaction.Config.OverlapSize, so this pins the documented cost.
func TestSWEdgeOverlapRepeatsTurns(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	m := &windowModel{replyLen: 50}
	s := &shapedSummarizer{size: 100}
	r, _ := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 2, OverlapSize: 1, Summarizer: s})

	for i := 1; i <= 5; i++ {
		if err := swTurn(t, r, "s", userText(i, 50, 0)); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
	}
	if s.callCount() < 2 {
		t.Fatalf("summarizer ran %d times, want at least 2", s.callCount())
	}
	repeated := strings.Contains(s.windows[0], "question 2 ") && strings.Contains(s.windows[1], "question 2 ")
	t.Logf("turn 2 in summary 1 and summary 2: %v; summaries in turn-5 prompt: %d", repeated, summariesIn(m.last()))
	if !repeated {
		t.Errorf("the overlapped turn was not handed to both summaries; windows: %q", s.windows[:2])
	}
	if got := summariesIn(m.last()); got < 2 {
		t.Errorf("turn-5 prompt carries %d summaries, want both overlapping ones", got)
	}
}

// TestSWEdgeSummaryLargerThanWindowGrowsPrompt: nothing checks that a summary
// is smaller than what it replaces, so a verbose summarizer makes compaction
// grow the prompt it exists to shrink.
func TestSWEdgeSummaryLargerThanWindowGrowsPrompt(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	compacted := &windowModel{replyLen: 100}
	plain := &windowModel{replyLen: 100}
	s := &shapedSummarizer{ratio: 3}
	rc, _ := newCompactionRunner(t, compacted, &compaction.Config{CompactionInterval: 2, Summarizer: s})
	rp, _ := newCompactionRunner(t, plain, nil)

	const turns = 9
	for i := 1; i <= turns; i++ {
		text := userText(i, 100, 0)
		if err := swTurn(t, rc, "s", text); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
		if err := swTurn(t, rp, "s", text); err != nil {
			t.Fatalf("turn %d (no compaction): %v", i, err)
		}
	}
	t.Logf("turn-%d prompt: %d chars with compaction (summary 3x its window), %d chars with none",
		turns, compacted.last().chars, plain.last().chars)
	if compacted.last().chars > plain.last().chars {
		t.Errorf("compaction grew the prompt: %d characters against %d with no compaction at all",
			compacted.last().chars, plain.last().chars)
	}
}

// TestSWEdgeFailingWindowStallsCompaction: the window is anchored at the oldest
// uncompacted turn, so a window the summarizer cannot handle is offered again
// on every later turn, and no later turn is ever compacted.
func TestSWEdgeFailingWindowStallsCompaction(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	m := &windowModel{replyLen: 50}
	s := &shapedSummarizer{size: 100, failIf: func(events []*session.Event) bool {
		for _, ev := range events {
			if ev.Content != nil && strings.Contains(contentTexts([]*genai.Content{ev.Content})[0], "POISON") {
				return true
			}
		}
		return false
	}}
	r, svc := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 1, Summarizer: s})

	const turns = 10
	yielded := 0
	for i := 1; i <= turns; i++ {
		text := userText(i, 50, 0)
		if i == 1 {
			text = "POISON " + text
		}
		if err := swTurn(t, r, "s", text); err != nil {
			if !errors.Is(err, compaction.ErrCompaction) {
				t.Fatalf("turn %d: %v", i, err)
			}
			yielded++
		}
	}
	stored := len(compactionEventsIn(getSession(t, svc, "u", "s")))
	t.Logf("compaction errors yielded to the caller: %d of %d turns", yielded, turns)
	t.Logf("one unsummarizable turn, then %d ordinary ones: summarizer calls %d, stored summaries %d", turns-1, s.callCount(), stored)
	if stored == 0 {
		t.Errorf("no turn after the unsummarizable one was ever compacted; the summarizer was asked %d times", s.callCount())
	}
}

// TestSWEdgeTranscriptCapStallsCompaction is the same stall reached through the
// built-in summarizer: a window whose rendered transcript stays over
// MaxTranscriptChars after per-part shrinking is refused, and it is the same
// window every turn.
func TestSWEdgeTranscriptCapStallsCompaction(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	summarizerModel := &windowModel{replyLen: 50}
	llmSummarizer, err := compaction.NewLLMSummarizer(compaction.LLMSummarizerConfig{Model: summarizerModel, MaxTranscriptChars: 2000})
	if err != nil {
		t.Fatalf("NewLLMSummarizer() error = %v", err)
	}
	m := &windowModel{replyLen: 50}
	r, svc := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 1, Summarizer: llmSummarizer})

	// Turn 1 carries many small parts, the shape a long tool loop has, so the
	// per-part cap derived from the budget is too small to help.
	parts := make([]*genai.Part, 400)
	for i := range parts {
		parts[i] = &genai.Part{Text: fmt.Sprintf("part %03d", i)}
	}
	for _, err := range r.Run(t.Context(), "u", "s", &genai.Content{Role: genai.RoleUser, Parts: parts}, agent.RunConfig{}) {
		if err != nil && !errors.Is(err, compaction.ErrCompaction) {
			t.Fatalf("turn 1: %v", err)
		}
	}
	const turns = 8
	for i := 2; i <= turns; i++ {
		if err := swTurn(t, r, "s", userText(i, 50, 0)); err != nil && !errors.Is(err, compaction.ErrCompaction) {
			t.Fatalf("turn %d: %v", i, err)
		}
	}
	stored := len(compactionEventsIn(getSession(t, svc, "u", "s")))
	t.Logf("MaxTranscriptChars=2000, turn 1 with 400 parts: summarizer model calls %d, stored summaries %d after %d turns",
		len(summarizerModel.prompts), stored, turns)
	if stored == 0 {
		t.Errorf("no turn was compacted after an oversized first turn: the same window was refused %d times", turns)
	}
}

// TestSWEdgeTailRetentionLeavesOlderSlidingSummaries: tail retention seeds only
// from the newest summary in scope, so with both strategies on, older
// sliding-window summaries are never folded and the prompt keeps growing even
// while tail retention fires.
func TestSWEdgeTailRetentionLeavesOlderSlidingSummaries(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	m := &windowModel{replyLen: 100}
	s := &shapedSummarizer{size: 300}
	r, _ := newCompactionRunner(t, m, &compaction.Config{
		CompactionInterval: 2,
		TokenThreshold:     1500, // 6,000 characters at windowModel's 4 characters per token
		EventRetentionSize: 1,
		Summarizer:         s,
	})

	const turns = 120
	sizes := map[int]int{}
	callsBefore := 0
	for i := 1; i <= turns; i++ {
		if err := swTurn(t, r, "s", userText(i, 100, 0)); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
		sizes[i] = m.last().chars
		if i == turns-20 {
			callsBefore = s.callCount()
		}
	}
	t.Logf("both strategies, threshold 6,000 chars: prompt chars at turn 40/%d: %d/%d; summaries in last prompt: %d; summarizer calls: %d total, %d in the last 20 turns",
		turns, sizes[40], sizes[turns], summariesIn(m.last()), s.callCount(), s.callCount()-callsBefore)
	if sizes[turns] > 4*1500 {
		t.Errorf("last prompt is %d characters, over the 6,000-character threshold, although tail retention ran on every turn", sizes[turns])
	}
	if got := summariesIn(m.last()); got > 2 {
		t.Errorf("last prompt carries %d summaries with tail retention enabled; older sliding-window summaries were never folded", got)
	}
	if sizes[turns] > 2*sizes[40] {
		t.Errorf("prompt grew from %d characters at turn 40 to %d at turn %d with tail retention enabled", sizes[40], sizes[turns], turns)
	}
}

// TestSWEdgeConcurrentTurnKeepsSummary: an ordinary turn landing while a
// summary is produced sits after the summarized range, so the race check must
// keep the summary.
func TestSWEdgeConcurrentTurnKeepsSummary(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	m := &windowModel{replyLen: 50}
	s := &shapedSummarizer{size: 100}
	r, svc := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 2, Summarizer: s})

	appended := 0
	s.onCall = func([]*session.Event) {
		sess := getSession(t, svc, "u", "s")
		ev := session.NewEvent(t.Context(), fmt.Sprintf("concurrent-%d", appended))
		ev.Author = "user"
		ev.Content = genai.NewContentFromText("a concurrent turn", genai.RoleUser)
		ev.Timestamp = time.Now()
		if err := svc.AppendEvent(t.Context(), sess, ev); err != nil {
			t.Errorf("AppendEvent() error = %v", err)
		}
		appended++
	}
	for i := 1; i <= 6; i++ {
		if err := swTurn(t, r, "s", userText(i, 50, 0)); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
	}
	stored := len(compactionEventsIn(getSession(t, svc, "u", "s")))
	t.Logf("a concurrent event appended during each of %d summarizations: stored summaries %d", s.callCount(), stored)
	if stored == 0 {
		t.Errorf("every summary was discarded although each concurrent event landed after its range")
	}
}

// TestSWEdgeInRangeAppendDiscardsSummary pins the race guard: an event stored
// inside the range while summarizing discards the summary. Done on every
// summarization, compaction never succeeds; that is the guard working, since
// keeping the summary would drop the event from every later prompt.
func TestSWEdgeInRangeAppendDiscardsSummary(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	m := &windowModel{replyLen: 50}
	s := &shapedSummarizer{size: 100}
	r, svc := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 2, Summarizer: s})

	appended := 0
	s.onCall = func(events []*session.Event) {
		sess := getSession(t, svc, "u", "s")
		ev := session.NewEvent(t.Context(), fmt.Sprintf("straggler-%d", appended))
		ev.Author = "user"
		ev.Content = genai.NewContentFromText("created inside the range, stored late", genai.RoleUser)
		ev.Timestamp = events[len(events)-1].Timestamp
		if err := svc.AppendEvent(t.Context(), sess, ev); err != nil {
			t.Errorf("AppendEvent() error = %v", err)
		}
		appended++
	}
	for i := 1; i <= 6; i++ {
		if err := swTurn(t, r, "s", userText(i, 50, 0)); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
	}
	stored := len(compactionEventsIn(getSession(t, svc, "u", "s")))
	t.Logf("an in-range event appended during each of %d summarizations: stored summaries %d", s.callCount(), stored)
	if stored != 0 {
		t.Errorf("stored %d summaries whose range an event landed in while summarizing", stored)
	}
}

// TestSWEdgeFailedTurnIsSummarizedLater: a failed turn skips compaction, but
// the next successful turn's window still covers it, so the failed turn's
// unanswered question ends up inside a summary one turn later.
func TestSWEdgeFailedTurnIsSummarizedLater(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	m := &windowModel{replyLen: 50}
	s := &shapedSummarizer{size: 100}
	r, _ := newCompactionRunner(t, m, &compaction.Config{CompactionInterval: 2, Summarizer: s})

	if err := swTurn(t, r, "s", userText(1, 50, 0)); err != nil {
		t.Fatalf("turn 1: %v", err)
	}
	m.setLimit(1) // the next turn's prompt cannot fit
	if err := swTurn(t, r, "s", "FAILED-TURN "+userText(2, 50, 0)); !errors.Is(err, errFakeContextTooLong) {
		t.Fatalf("turn 2: error = %v, want the context-window error", err)
	}
	m.setLimit(0)
	if err := swTurn(t, r, "s", userText(3, 50, 0)); err != nil {
		t.Fatalf("turn 3: %v", err)
	}
	summarized := false
	for _, w := range s.windows {
		summarized = summarized || strings.Contains(w, "FAILED-TURN")
	}
	t.Logf("summarizer calls %d; failed turn inside a summary: %v", s.callCount(), summarized)
	if summarized {
		t.Errorf("the failed turn's unanswered question was summarized by the next successful turn")
	}
}

// factEchoModel is a fake summarizer model: it writes a long summary that ends
// with every planted fact it can see in its prompt, the way a model might put
// a "Durable facts" section last.
type factEchoModel struct {
	padding int

	mu      sync.Mutex
	prompts []string
}

func (m *factEchoModel) Name() string { return "fact-echo" }

func (*factEchoModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *factEchoModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	text := strings.Join(contentTexts(req.Contents), "\n")
	m.mu.Lock()
	m.prompts = append(m.prompts, text)
	m.mu.Unlock()
	summary := padTo("Summary. ", m.padding) + " Durable facts: " + strings.Join(uniqueFacts(text), " ")
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: genai.NewContentFromText(summary, "model")}, nil)
	}
}

// TestSWEdgeRollingSummaryTruncatedOnReSummarize: the built-in summarizer caps
// every rendered part at MaxToolContentChars (2,000 by default), including the
// previous summary seeded into the window, so a rolling summary longer than
// that loses its tail on the next pass, and a durable fact listed there is
// gone for good.
func TestSWEdgeRollingSummaryTruncatedOnReSummarize(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	summarizerModel := &factEchoModel{padding: 2500}
	summ, err := compaction.NewLLMSummarizer(compaction.LLMSummarizerConfig{Model: summarizerModel})
	if err != nil {
		t.Fatalf("NewLLMSummarizer() error = %v", err)
	}
	m := &windowModel{replyLen: 100}
	r, _ := newCompactionRunner(t, m, &compaction.Config{TokenThreshold: 100, EventRetentionSize: 1, Summarizer: summ})

	for i := 1; i <= 8; i++ {
		text := userText(i, 100, 0)
		if i == 1 {
			text = "FACT-1 " + text
		}
		if err := swTurn(t, r, "s", text); err != nil {
			t.Fatalf("turn %d: %v", i, err)
		}
	}
	summarizerModel.mu.Lock()
	passes := len(summarizerModel.prompts)
	summarizerModel.mu.Unlock()
	kept := strings.Contains(strings.Join(m.last().contents, "\n"), "FACT-1")
	t.Logf("tail retention with the default summarizer, %d-char summaries ending in a durable-facts list: %d passes; FACT-1 in the last prompt: %v", summarizerModel.padding, passes, kept)
	if passes < 2 {
		t.Fatalf("only %d summarizer passes ran, so nothing was re-summarized", passes)
	}
	if !kept {
		t.Errorf("FACT-1 was dropped: the previous summary was cut to 2,000 characters before its durable-facts list when it was re-summarized")
	}
}
