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

// Shared fakes for the runner benchmarks: a fake model with a context window,
// fake summarizers that record what they were handed, and helpers. Symbols
// carry an eval prefix.

package runnerbench

import (
	"context"
	"encoding/json"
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
	"google.golang.org/adk/v2/internal/compactioninternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// errEvalContextTooLong stands in for a provider's "prompt is too long".
var errEvalContextTooLong = errors.New("eval model: prompt is longer than the context window")

// evalModel is a fake LLM with a hard context window in prompt characters.
// A prompt over the window fails the call. Successful calls report a prompt
// token count of chars/4, so tail retention sees a count that moves with the
// prompt.
type evalModel struct {
	limit    int // max prompt chars, 0 means unlimited
	replyLen int
	name     string
	// noUsage, when set, reports no UsageMetadata at all.
	noUsage bool

	mu      sync.Mutex
	prompts []evalPrompt
}

type evalPrompt struct {
	chars    int
	contents []string
	failed   bool
}

func (m *evalModel) Name() string {
	if m.name != "" {
		return m.name
	}
	return "eval-model"
}

func (m *evalModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	texts := evalContentTexts(req.Contents)
	chars := 0
	for _, s := range texts {
		chars += len(s)
	}
	m.mu.Lock()
	failed := m.limit > 0 && chars > m.limit
	m.prompts = append(m.prompts, evalPrompt{chars: chars, contents: texts, failed: failed})
	n := len(m.prompts)
	limit := m.limit
	m.mu.Unlock()
	return func(yield func(*model.LLMResponse, error) bool) {
		if failed {
			yield(nil, fmt.Errorf("%w: %d characters against a window of %d", errEvalContextTooLong, chars, limit))
			return
		}
		resp := &model.LLMResponse{Content: genai.NewContentFromText(evalPad(fmt.Sprintf("answer %d ", n), m.replyLen), "model")}
		if !m.noUsage {
			resp.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: int32(chars / 4)}
		}
		yield(resp, nil)
	}
}

func (m *evalModel) snapshot() []evalPrompt {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]evalPrompt(nil), m.prompts...)
}

func (m *evalModel) last() evalPrompt {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.prompts) == 0 {
		return evalPrompt{}
	}
	return m.prompts[len(m.prompts)-1]
}

func evalContentTexts(contents []*genai.Content) []string {
	out := make([]string, 0, len(contents))
	for _, c := range contents {
		if c == nil {
			continue
		}
		var b strings.Builder
		for _, p := range c.Parts {
			if p == nil {
				continue
			}
			b.WriteString(p.Text)
			if p.FunctionCall != nil {
				b.WriteString("call:" + p.FunctionCall.Name)
			}
			if p.FunctionResponse != nil {
				b.WriteString("resp:" + p.FunctionResponse.Name)
			}
		}
		out = append(out, b.String())
	}
	return out
}

// evalSummaryMarker opens every summary evalSummarizer writes.
const evalSummaryMarker = "[S"

var evalFactPattern = regexp.MustCompile(`FACT-\d+`)

// evalSummarizer returns summaries of a chosen size and records what it was
// handed, so a suite can count summarizer calls and input/output chars.
type evalSummarizer struct {
	size      int     // summary length in chars when ratio is 0
	ratio     float64 // when > 0, summary length is this fraction of the input
	keepFacts int     // copies up to this many planted facts, newest kept
	// failIf, when set, makes the call fail for the windows it returns true for.
	failIf func(call int, events []*session.Event) bool

	mu       sync.Mutex
	calls    int
	inChars  int
	outChars int
	windows  [][]string // authors per window
}

func (s *evalSummarizer) SummarizeEvents(_ context.Context, events []*session.Event) (compaction.SummarizeResult, error) {
	var b strings.Builder
	authors := make([]string, 0, len(events))
	for _, ev := range events {
		authors = append(authors, ev.Author)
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
	s.inChars += len(text)
	s.windows = append(s.windows, authors)
	s.mu.Unlock()
	if s.failIf != nil && s.failIf(n, events) {
		return compaction.SummarizeResult{}, errors.New("eval summarizer: refused this window")
	}
	size := s.size
	if s.ratio > 0 {
		size = int(float64(len(text)) * s.ratio)
	}
	summary := fmt.Sprintf("%s%d] ", evalSummaryMarker, n)
	if s.keepFacts > 0 {
		facts := evalUniqueFacts(text)
		if len(facts) > s.keepFacts {
			facts = facts[len(facts)-s.keepFacts:]
		}
		summary += strings.Join(facts, " ") + " "
	}
	summary = evalPad(summary, size)
	s.mu.Lock()
	s.outChars += len(summary)
	s.mu.Unlock()
	return compaction.SummarizeResult{Content: genai.NewContentFromText(summary, "model")}, nil
}

func (s *evalSummarizer) stats() (calls, in, out int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls, s.inChars, s.outChars
}

// evalFactEchoModel is a summarizer model for compaction.LLMSummarizer: it
// writes padding chars, then every planted fact it sees, the way a model puts
// a durable-facts list last. It records the prompt chars it was handed.
type evalFactEchoModel struct {
	padding int

	mu      sync.Mutex
	calls   int
	inChars int
	outChar int
}

func (m *evalFactEchoModel) Name() string { return "eval-fact-echo" }

func (m *evalFactEchoModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	text := strings.Join(evalContentTexts(req.Contents), "\n")
	summary := evalPad("Summary. ", m.padding) + " Durable facts: " + strings.Join(evalUniqueFacts(text), " ")
	m.mu.Lock()
	m.calls++
	m.inChars += len(text)
	m.outChar += len(summary)
	m.mu.Unlock()
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: genai.NewContentFromText(summary, "model")}, nil)
	}
}

func (m *evalFactEchoModel) stats() (calls, in, out int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls, m.inChars, m.outChar
}

func evalUniqueFacts(text string) []string {
	seen := map[string]bool{}
	var out []string
	for _, f := range evalFactPattern.FindAllString(text, -1) {
		if !seen[f] {
			seen[f] = true
			out = append(out, f)
		}
	}
	return out
}

func evalPad(s string, n int) string {
	if len(s) >= n {
		return s
	}
	return s + strings.Repeat(".", n-len(s))
}

// evalUserText is user turn i, padded to n chars, with FACT-i on every
// factEvery-th turn.
func evalUserText(i, n, factEvery int) string {
	s := fmt.Sprintf("question %d ", i)
	if factEvery > 0 && i%factEvery == 0 {
		s += fmt.Sprintf("FACT-%d ", i)
	}
	return evalPad(s, n)
}

// evalTurn runs one user turn to completion and returns the first error.
func evalTurn(ctx context.Context, r *runner.Runner, sessionID, text string) error {
	var first error
	for _, err := range r.Run(ctx, "u", sessionID, genai.NewContentFromText(text, genai.RoleUser), agent.RunConfig{}) {
		if err != nil && first == nil {
			first = err
		}
	}
	return first
}

func evalCommonPrefix(a, b []string) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

// evalRawEvents counts the events prompt assembly still presents raw because
// no stored summary covers them.
func evalRawEvents(ctx context.Context, svc session.Service, appName, sessionID string) int {
	resp, err := svc.Get(ctx, &session.GetRequest{AppName: appName, UserID: "u", SessionID: sessionID})
	if err != nil || resp.Session == nil {
		return -1
	}
	var all []*session.Event
	for ev := range resp.Session.Events().All() {
		all = append(all, ev)
	}
	raw := 0
	for _, ev := range compactioninternal.Apply(all) {
		if ev.Actions.Compaction == nil {
			raw++
		}
	}
	return raw
}

// evalEmit prints one result record as a line of JSON prefixed with ADKEVAL,
// so a script can pick the records out of go test -json output.
func evalEmit(t testing.TB, rec any) {
	t.Helper()
	b, err := json.Marshal(rec)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Printf("ADKEVAL %s\n", b)
}

// evalSkipUnless skips unless env var name is "1".
func evalSkipUnless(t testing.TB, name string) {
	t.Helper()
	if os.Getenv(name) != "1" {
		t.Skipf("measurement suite; set %s=1 to run", name)
	}
}

func (*evalModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (*evalFactEchoModel) Capabilities() model.Capabilities { return model.Capabilities{} }
