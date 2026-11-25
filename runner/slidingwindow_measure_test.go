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
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// Measurement parameters shared by every option, so the options differ only in
// how they compact.
const (
	measureTurns     = 1000
	measureUserLen   = 200
	measureReplyLen  = 400
	measureSummary   = 600
	measureWindow    = 100_000 // prompt characters the fake model accepts
	measureInterval  = 2
	measureFactEvery = 10 // a planted fact every 10th user turn
	measureKeepFacts = 20 // the summarizer carries at most this many facts
)

// measureOption is one compaction setup under measurement.
type measureOption struct {
	name   string
	config func(s compaction.Summarizer) *compaction.Config
	// callbacks, when set, run before every model call.
	callbacks []llmagent.BeforeModelCallback
}

// measureOptions lists the setups available on this branch. A branch that adds
// a compaction option adds its row here.
var measureOptions = []measureOption{
	{
		name: "today",
		config: func(s compaction.Summarizer) *compaction.Config {
			return &compaction.Config{CompactionInterval: measureInterval, Summarizer: s}
		},
	},
	{
		name: "drop-oldest-20",
		config: func(s compaction.Summarizer) *compaction.Config {
			return &compaction.Config{CompactionInterval: measureInterval, Summarizer: s}
		},
		callbacks: []llmagent.BeforeModelCallback{dropOldestSummaries(20)},
	},
	{
		name: "tail-retention-only",
		config: func(s compaction.Summarizer) *compaction.Config {
			return &compaction.Config{TokenThreshold: 6000, EventRetentionSize: 4, Summarizer: s}
		},
	},
}

// dropOldestSummaries keeps only the newest keep summaries in each request. It
// is the drop-oldest baseline, applied where a user could apply it today.
func dropOldestSummaries(keep int) llmagent.BeforeModelCallback {
	isSummary := func(p *genai.Part) bool { return p != nil && strings.HasPrefix(p.Text, summaryMarker) }
	return func(_ agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
		total := 0
		for _, c := range req.Contents {
			if c != nil {
				for _, p := range c.Parts {
					if isSummary(p) {
						total++
					}
				}
			}
		}
		drop := total - keep
		if drop <= 0 {
			return nil, nil
		}
		// Rebuilt rather than edited in place: the contents belong to the
		// request builder.
		contents := make([]*genai.Content, 0, len(req.Contents))
		for _, c := range req.Contents {
			if c == nil {
				continue
			}
			parts := make([]*genai.Part, 0, len(c.Parts))
			for _, p := range c.Parts {
				if drop > 0 && isSummary(p) {
					drop--
					continue
				}
				parts = append(parts, p)
			}
			if len(parts) > 0 {
				contents = append(contents, &genai.Content{Role: c.Role, Parts: parts})
			}
		}
		req.Contents = contents
		return nil, nil
	}
}

// measureResult is what one option produced over measureTurns turns.
type measureResult struct {
	Option           string  `json:"option"`
	Turns            int     `json:"turns"`
	Window           int     `json:"window_chars"`
	MaxPrompt        int     `json:"max_prompt_chars"`
	FinalPrompt      int     `json:"final_prompt_chars"`
	FirstOverflow    int     `json:"first_overflow_turn"` // 0 means none
	FailedTurns      int     `json:"failed_turns"`
	SummarizerCalls  int     `json:"summarizer_calls"`
	PrefixKeptPct    float64 `json:"prefix_kept_pct"`   // turns whose prompt starts with the previous prompt
	SharedPrefixPct  float64 `json:"shared_prefix_pct"` // mean share of a prompt's chars in a prefix shared with the previous one
	FactsPlanted     int     `json:"facts_planted"`
	FactsInFinal     int     `json:"facts_in_final_prompt"`
	FactsInLastOK    int     `json:"facts_in_last_successful_prompt"`
	LastOKTurn       int     `json:"last_successful_turn"`
	SummariesInFinal int     `json:"summaries_in_final_prompt"`
	PromptChars      []int   `json:"prompt_chars"`
	Failed           []bool  `json:"failed"`
}

// TestSWMeasure runs every option for measureTurns fake turns and prints one
// JSON line per option, prefixed SWMEASURE. Set ADK_SW_MEASURE=1 to run it.
// ADK_SW_MEASURE_ONLY limits it to a comma-separated list of option names.
func TestSWMeasure(t *testing.T) {
	if os.Getenv("ADK_SW_MEASURE") != "1" {
		t.Skip("sliding-window measurement; set ADK_SW_MEASURE=1 to run")
	}
	only := os.Getenv("ADK_SW_MEASURE_ONLY")
	for _, opt := range measureOptions {
		if only != "" && !strings.Contains(","+only+",", ","+opt.name+",") {
			continue
		}
		t.Run(opt.name, func(t *testing.T) {
			t.Parallel()
			res := measure(t, opt)
			line, err := json.Marshal(res)
			if err != nil {
				t.Fatal(err)
			}
			fmt.Printf("SWMEASURE %s\n", line)
			t.Logf("%s: max %d chars, first overflow %d, failed %d, summarizer calls %d, prefix kept %.1f%%, shared prefix %.1f%%, facts final %d/%d, last ok turn %d (%d facts)",
				res.Option, res.MaxPrompt, res.FirstOverflow, res.FailedTurns, res.SummarizerCalls, res.PrefixKeptPct, res.SharedPrefixPct,
				res.FactsInFinal, res.FactsPlanted, res.LastOKTurn, res.FactsInLastOK)
		})
	}
}

func measure(t *testing.T, opt measureOption) measureResult {
	m := &windowModel{limit: measureWindow, replyLen: measureReplyLen}
	s := &shapedSummarizer{size: measureSummary, keepFacts: measureKeepFacts}
	root, err := llmagent.New(llmagent.Config{Name: "assistant", Model: m, BeforeModelCallbacks: opt.callbacks})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	r, err := New(Config{
		AppName:           "compaction_app",
		Agent:             root,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		Compaction:        opt.config(s),
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}

	res := measureResult{Option: opt.name, Turns: measureTurns, Window: measureWindow}
	var prev swPrompt
	prefixKept, comparisons := 0, 0
	shared := 0.0
	for i := 1; i <= measureTurns; i++ {
		if i%measureFactEvery == 0 {
			res.FactsPlanted++
		}
		err := swTurn(t, r, "s", userText(i, measureUserLen, measureFactEvery))
		if err != nil && !errors.Is(err, errFakeContextTooLong) && !errors.Is(err, compaction.ErrCompaction) {
			t.Fatalf("turn %d: %v", i, err)
		}
		p := m.last()
		res.PromptChars = append(res.PromptChars, p.chars)
		res.Failed = append(res.Failed, p.failed)
		res.MaxPrompt = max(res.MaxPrompt, p.chars)
		if p.failed {
			res.FailedTurns++
			if res.FirstOverflow == 0 {
				res.FirstOverflow = i
			}
			continue
		}
		if prev.contents != nil {
			comparisons++
			n := commonPrefix(prev.contents, p.contents)
			if n == len(prev.contents) {
				prefixKept++
			}
			chars := 0
			for _, c := range p.contents[:n] {
				chars += len(c)
			}
			shared += float64(chars) / float64(p.chars)
		}
		prev = p
		res.LastOKTurn = i
		res.FactsInLastOK = len(uniqueFacts(strings.Join(p.contents, "\n")))
	}
	final := m.last()
	res.FinalPrompt = final.chars
	res.FactsInFinal = len(uniqueFacts(strings.Join(final.contents, "\n")))
	res.SummariesInFinal = summariesIn(final)
	res.SummarizerCalls = s.callCount()
	if comparisons > 0 {
		res.PrefixKeptPct = 100 * float64(prefixKept) / float64(comparisons)
		res.SharedPrefixPct = 100 * shared / float64(comparisons)
	}
	return res
}

// commonPrefix returns how many leading contents a and b share.
func commonPrefix(a, b []string) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}
