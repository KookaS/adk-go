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
	"os"
	"regexp"
	"strings"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// errFakeContextTooLong is what windowModel fails with when a prompt does not
// fit, standing in for a provider's "prompt is too long" rejection.
var errFakeContextTooLong = errors.New("fake model: prompt is longer than the context window")

// windowModel is a fake LLM with a hard context window measured in prompt
// characters. A prompt over the window fails the call, the way a provider
// rejects a prompt that is too long, so a test can find the turn at which a
// session stops fitting.
//
// Successful calls report a prompt token count of a quarter of the prompt's
// characters, so tail retention sees a count that moves with the prompt.
type windowModel struct {
	limit    int // max prompt characters; 0 means unlimited
	replyLen int // length of each reply

	mu      sync.Mutex
	prompts []swPrompt
}

// swPrompt is one prompt a windowModel received.
type swPrompt struct {
	chars    int
	contents []string // text of each content, in order
	failed   bool
}

func (m *windowModel) Name() string { return "window-model" }

func (*windowModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *windowModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	texts := contentTexts(req.Contents)
	chars := 0
	for _, s := range texts {
		chars += len(s)
	}
	m.mu.Lock()
	limit := m.limit
	failed := limit > 0 && chars > limit
	m.prompts = append(m.prompts, swPrompt{chars: chars, contents: texts, failed: failed})
	n := len(m.prompts)
	m.mu.Unlock()

	return func(yield func(*model.LLMResponse, error) bool) {
		if failed {
			yield(nil, fmt.Errorf("%w: %d characters against a window of %d", errFakeContextTooLong, chars, limit))
			return
		}
		yield(&model.LLMResponse{
			Content:       genai.NewContentFromText(padTo(fmt.Sprintf("answer %d ", n), m.replyLen), "model"),
			UsageMetadata: &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: int32(chars / 4)},
		}, nil)
	}
}

// setLimit changes the window between turns.
func (m *windowModel) setLimit(limit int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.limit = limit
}

// last returns the most recent prompt.
func (m *windowModel) last() swPrompt {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.prompts) == 0 {
		return swPrompt{}
	}
	return m.prompts[len(m.prompts)-1]
}

// contentTexts returns the concatenated text of each content.
func contentTexts(contents []*genai.Content) []string {
	out := make([]string, 0, len(contents))
	for _, c := range contents {
		if c == nil {
			continue
		}
		var b strings.Builder
		for _, p := range c.Parts {
			if p != nil {
				b.WriteString(p.Text)
			}
		}
		out = append(out, b.String())
	}
	return out
}

// summaryMarker opens every summary a shapedSummarizer writes, followed by its
// call number, so a test can count summaries in a prompt.
const summaryMarker = "[S"

// factPattern matches the planted facts a test places in user messages.
var factPattern = regexp.MustCompile(`FACT-\d+`)

// shapedSummarizer returns summaries of a chosen size, so a test controls how
// much each compaction adds to the prompt.
type shapedSummarizer struct {
	// size is the summary length in characters, used when ratio is zero.
	size int
	// ratio, when positive, makes the summary this fraction of the length of
	// the text it was handed.
	ratio float64
	// keepFacts copies up to this many planted facts found in the window into
	// the summary verbatim, newest first, the way the default prompt asks a
	// model to carry durable facts forward. It is a mechanical stand-in for
	// recall, not a measure of summary quality.
	keepFacts int
	// failIf, when set, makes the call fail for a window it returns true for.
	failIf func(events []*session.Event) bool
	// onCall, when set, runs before the summary is returned.
	onCall func(events []*session.Event)

	mu      sync.Mutex
	calls   int
	windows []string // concatenated text of each window handed over
}

func (s *shapedSummarizer) SummarizeEvents(_ context.Context, events []*session.Event) (compaction.SummarizeResult, error) {
	var b strings.Builder
	for _, ev := range events {
		if ev.Content != nil {
			for _, p := range ev.Content.Parts {
				if p != nil {
					b.WriteString(p.Text)
					b.WriteString("\n")
				}
			}
		}
	}
	text := b.String()

	s.mu.Lock()
	s.calls++
	n := s.calls
	s.windows = append(s.windows, text)
	s.mu.Unlock()

	if s.onCall != nil {
		s.onCall(events)
	}
	if s.failIf != nil && s.failIf(events) {
		return compaction.SummarizeResult{}, errors.New("shaped summarizer: refused this window")
	}

	size := s.size
	if s.ratio > 0 {
		size = int(float64(len(text)) * s.ratio)
	}
	summary := fmt.Sprintf("%s%d] ", summaryMarker, n)
	if s.keepFacts > 0 {
		facts := uniqueFacts(text)
		if len(facts) > s.keepFacts {
			facts = facts[len(facts)-s.keepFacts:]
		}
		summary += strings.Join(facts, " ") + " "
	}
	return compaction.SummarizeResult{Content: genai.NewContentFromText(padTo(summary, size), "model")}, nil
}

func (s *shapedSummarizer) callCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls
}

// uniqueFacts returns the planted facts in text in first-seen order.
func uniqueFacts(text string) []string {
	seen := make(map[string]bool)
	var out []string
	for _, f := range factPattern.FindAllString(text, -1) {
		if !seen[f] {
			seen[f] = true
			out = append(out, f)
		}
	}
	return out
}

// padTo pads s with dots to n characters. A string already that long is
// returned unchanged.
func padTo(s string, n int) string {
	if len(s) >= n {
		return s
	}
	return s + strings.Repeat(".", n-len(s))
}

// summariesIn counts the summaries a shapedSummarizer wrote that appear in p.
func summariesIn(p swPrompt) int {
	n := 0
	for _, c := range p.contents {
		n += strings.Count(c, summaryMarker)
	}
	return n
}

// swTurn runs one user turn to completion and returns the first error the
// run yielded, if any. Compaction errors are returned like any other.
func swTurn(t *testing.T, r *Runner, sessionID, text string) error {
	t.Helper()
	var first error
	for _, err := range r.Run(t.Context(), "u", sessionID, genai.NewContentFromText(text, genai.RoleUser), agent.RunConfig{}) {
		if err != nil && first == nil {
			first = err
		}
	}
	return first
}

// userText returns the text of user turn i, padded to n characters, with a
// planted fact on every factEvery-th turn when factEvery is positive.
func userText(i, n, factEvery int) string {
	s := fmt.Sprintf("question %d ", i)
	if factEvery > 0 && i%factEvery == 0 {
		s += fmt.Sprintf("FACT-%d ", i)
	}
	return padTo(s, n)
}

// skipUnlessEdgeRepro skips a sliding-window edge-case probe unless
// ADK_SW_EDGE=1. The probes assert the behavior a user would want and several
// fail today by design, so they stay out of an ordinary test run.
func skipUnlessEdgeRepro(t *testing.T) {
	t.Helper()
	if os.Getenv("ADK_SW_EDGE") != "1" {
		t.Skip("sliding-window edge-case probe; set ADK_SW_EDGE=1 to run")
	}
}
