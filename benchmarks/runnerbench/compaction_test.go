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

// The compaction suite (TestEvalCompaction) and the compaction benchmarks
// (BenchmarkEvalCompaction): scripted sessions run under each compaction
// setup, measuring prompt size, prefix reuse, summarizer work and fact
// retention. Options are set through compaction.Config only.

package runnerbench

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// evalWorkload is one scripted session shape.
type evalWorkload struct {
	name      string
	turns     int // default turn count for the compaction suite
	benchTurn int // turn count per benchmark iteration
	userLen   int
	replyLen  int
	window    int // model context window in chars, 0 = unlimited
	factEvery int
	// summarizer settings
	summary   int
	keepFacts int
	// fanOut builds planner -> parallel(node_a, node_b) -> answer per turn.
	fanOut bool
	// llmSummarizer uses compaction.LLMSummarizer over evalFactEchoModel with
	// this padding, instead of evalSummarizer.
	llmSummarizer int
	options       []string
	noBench       bool
}

// evalOption is one compaction setup: sw-* options are sliding-window
// compaction every N invocations, tr options are tail retention above a token
// threshold, and both combines the two.
type evalOption struct {
	name string
	set  func(*compaction.Config)
	none bool // no compaction at all
}

var evalOptions = map[string]evalOption{
	"none":  {name: "none", none: true},
	"sw-i1": {name: "sw-i1", set: func(c *compaction.Config) { c.CompactionInterval = 1 }},
	"sw-i2": {name: "sw-i2", set: func(c *compaction.Config) { c.CompactionInterval = 2 }},
	"sw-i4": {name: "sw-i4", set: func(c *compaction.Config) { c.CompactionInterval = 4 }},
	"sw-i2-overlap1": {name: "sw-i2-overlap1", set: func(c *compaction.Config) {
		c.CompactionInterval, c.OverlapSize = 2, 1
	}},
	"tr": {name: "tr", set: func(c *compaction.Config) { c.TokenThreshold, c.EventRetentionSize = 6000, 4 }},
	"both": {name: "both", set: func(c *compaction.Config) {
		c.CompactionInterval, c.TokenThreshold, c.EventRetentionSize = 2, 6000, 4
	}},
	// For the llmsumm workload: tail retention that fires every turn.
	"tr-tight": {name: "tr-tight", set: func(c *compaction.Config) { c.TokenThreshold, c.EventRetentionSize = 100, 1 }},
	"both-tight": {name: "both-tight", set: func(c *compaction.Config) {
		c.CompactionInterval, c.TokenThreshold, c.EventRetentionSize = 2, 100, 1
	}},
}

var evalWorkloads = []evalWorkload{
	{
		// Long chat against a hard 100,000-char window.
		name: "chat", turns: 1000, benchTurn: 200, userLen: 200, replyLen: 400, window: 100_000, factEvery: 10,
		summary: 600, keepFacts: 20,
		options: []string{"none", "sw-i1", "sw-i2", "sw-i2-overlap1", "tr", "both"},
	},
	{
		// chat with a summarizer that carries every fact it sees, so fact
		// retention measures the compaction code rather than the fake's cap.
		// chat keeps at most 20 facts per summary, which bounds any option
		// that collapses history into one rolling summary.
		name: "chat-faithful", turns: 1000, benchTurn: 200, userLen: 200, replyLen: 400, window: 100_000, factEvery: 10,
		summary: 600, keepFacts: 1 << 20, noBench: true,
		options: []string{"sw-i2", "tr", "both"},
	},
	{
		// Short turns, verbose summaries: a summary larger than its window.
		name: "short", turns: 200, benchTurn: 100, userLen: 60, replyLen: 60, factEvery: 10,
		summary: 600, keepFacts: 20,
		options: []string{"none", "sw-i1", "sw-i2", "sw-i4", "both"},
	},
	{
		// A workflow fanning out to two parallel agents every turn.
		name: "fanout", turns: 100, benchTurn: 40, userLen: 100, replyLen: 100, factEvery: 10,
		summary: 200, keepFacts: 20, fanOut: true,
		options: []string{"none", "sw-i1", "sw-i2", "both"},
	},
	{
		// Tail retention with the built-in LLMSummarizer and a 2,500-char
		// rolling summary that lists durable facts last.
		name: "llmsumm", turns: 40, benchTurn: 20, userLen: 100, replyLen: 100, factEvery: 5,
		llmSummarizer: 2500,
		options:       []string{"tr-tight", "both-tight"},
	},
}

// evalResult is what one option produced on one workload. Field names carry
// their units.
type evalResult struct {
	Suite              string  `json:"suite"`
	Workload           string  `json:"workload"`
	Option             string  `json:"option"`
	Turns              int     `json:"turns"`
	ModelCalls         int     `json:"model_calls"`
	PromptChars        int     `json:"prompt_chars_total"`
	OKCalls            int     `json:"accepted_model_calls"`
	PromptCharsPerCall float64 `json:"prompt_chars_per_call"`          // mean over accepted calls
	UncachedPerCall    float64 `json:"uncached_prompt_chars_per_call"` // mean over accepted calls
	PeakPromptChars    int     `json:"peak_prompt_chars"`
	FinalPromptChars   int     `json:"final_prompt_chars"`
	UncachedChars      int     `json:"uncached_prompt_chars_total"`
	CachedChars        int     `json:"cached_prompt_chars_total"`
	PrefixReusePct     float64 `json:"prefix_reuse_pct"`
	OutputChars        int     `json:"model_output_chars_total"`
	SummarizerCalls    int     `json:"summarizer_calls"`
	SummarizerInChars  int     `json:"summarizer_input_chars_total"`
	SummarizerOutChars int     `json:"summarizer_output_chars_total"`
	FactsPlanted       int     `json:"facts_planted"`
	FactsKept          int     `json:"facts_kept_last_ok_prompt"` // in the last prompt the model accepted
	FactsInFinal       int     `json:"facts_in_final_prompt"`     // in the last prompt sent, even if rejected
	LastOKTurnCall     int     `json:"last_ok_model_call"`
	FactsKeptPct       float64 `json:"facts_kept_pct"` // of all facts planted
	LastOKTurn         int     `json:"last_ok_turn"`   // last turn whose model calls all succeeded
	FactsByLastOK      int     `json:"facts_planted_by_last_ok_turn"`
	FactsReachablePct  float64 `json:"facts_kept_of_reachable_pct"` // of facts planted up to last_ok_turn
	// Parallel-node agents of the fanout workload (node_a, node_b), measured
	// apart from the root model, which serves the planner and the answer.
	NodeOKCalls       int     `json:"node_accepted_model_calls,omitempty"`
	NodePromptChars   int     `json:"node_prompt_chars_total,omitempty"`
	NodePromptPer     float64 `json:"node_prompt_chars_per_call,omitempty"`
	NodePeakPrompt    int     `json:"node_peak_prompt_chars,omitempty"`
	NodeUncached      int     `json:"node_uncached_prompt_chars_total,omitempty"`
	NodeCached        int     `json:"node_cached_prompt_chars_total,omitempty"`
	NodeOutputChars   int     `json:"node_model_output_chars_total,omitempty"`
	FailedTurns       int     `json:"failed_turns"`
	FirstOverflowTurn int     `json:"first_overflow_turn"`
	CompactionErrors  int     `json:"compaction_errors"`
	RawEventsEnd      int     `json:"raw_events_end"`
}

func evalTurnsFor(w evalWorkload, bench bool) int {
	if bench {
		if v, err := strconv.Atoi(os.Getenv("ADKEVAL_BENCH_TURNS_" + strings.ToUpper(w.name))); err == nil && v > 0 {
			return v
		}
		return w.benchTurn
	}
	if v, err := strconv.Atoi(os.Getenv("ADKEVAL_TURNS_" + strings.ToUpper(w.name))); err == nil && v > 0 {
		return v
	}
	return w.turns
}

// evalOnly filters by a comma-separated env list; empty keeps everything.
func evalOnly(env, name string) bool {
	only := os.Getenv(env)
	return only == "" || strings.Contains(","+only+",", ","+name+",")
}

// evalBuild builds the runner for one workload and option.
func evalBuild(w evalWorkload, opt evalOption) (r *runner.Runner, svc session.Service, root *evalModel, nodes []*evalModel, summ *evalSummarizer, echo *evalFactEchoModel, err error) {
	root = &evalModel{limit: w.window, replyLen: w.replyLen, name: "root"}
	var cfg *compaction.Config
	if !opt.none {
		cfg = &compaction.Config{}
		if w.llmSummarizer > 0 {
			echo = &evalFactEchoModel{padding: w.llmSummarizer}
			ls, lerr := compaction.NewLLMSummarizer(compaction.LLMSummarizerConfig{Model: echo})
			if lerr != nil {
				return nil, nil, nil, nil, nil, nil, lerr
			}
			cfg.Summarizer = ls
		} else {
			summ = &evalSummarizer{size: w.summary, keepFacts: w.keepFacts}
			cfg.Summarizer = summ
		}
		opt.set(cfg)
	}
	var top agent.Agent
	if w.fanOut {
		mk := func(name string, m *evalModel) agent.Agent {
			a, aerr := llmagent.New(llmagent.Config{Name: name, Model: m})
			if aerr != nil {
				err = aerr
			}
			return a
		}
		nodes = []*evalModel{{replyLen: w.replyLen, name: "node_a"}, {replyLen: w.replyLen, name: "node_b"}}
		fan, ferr := parallelagent.New(parallelagent.Config{AgentConfig: agent.Config{Name: "fan", SubAgents: []agent.Agent{
			mk("node_a", nodes[0]), mk("node_b", nodes[1]),
		}}})
		if ferr != nil {
			return nil, nil, nil, nil, nil, nil, ferr
		}
		top, err = sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "flow", SubAgents: []agent.Agent{
			mk("planner", root), fan, mk("answer", root),
		}}})
	} else {
		top, err = llmagent.New(llmagent.Config{Name: "assistant", Model: root})
	}
	if err != nil {
		return nil, nil, nil, nil, nil, nil, err
	}
	svc = session.InMemoryService()
	r, err = runner.New(runner.Config{AppName: "eval_app", Agent: top, SessionService: svc, AutoCreateSession: true, Compaction: cfg})
	return r, svc, root, nodes, summ, echo, err
}

// evalPromptStats sums prompt metrics over one model's accepted calls, in
// order. The cached share is the leading contents identical to the previous
// accepted call of the same model.
type evalPromptStats struct {
	calls, okCalls, prompt, peak, uncached, cached int
	lastOK                                         evalPrompt
	lastOKCall                                     int
}

func evalStats(prompts []evalPrompt) evalPromptStats {
	var st evalPromptStats
	var prev []string
	for i, p := range prompts {
		st.calls++
		st.peak = max(st.peak, p.chars)
		if p.failed {
			continue
		}
		st.okCalls++
		st.prompt += p.chars
		shared := 0
		if prev != nil {
			for _, c := range p.contents[:evalCommonPrefix(prev, p.contents)] {
				shared += len(c)
			}
		}
		st.cached += shared
		st.uncached += p.chars - shared
		prev = p.contents
		st.lastOK = p
		st.lastOKCall = i + 1
	}
	return st
}

// evalRun drives one session and measures it.
func evalRun(ctx context.Context, tb testing.TB, w evalWorkload, opt evalOption, turns int) evalResult {
	res := evalResult{Suite: "compaction", Workload: w.name, Option: opt.name, Turns: turns}
	r, svc, root, nodes, summ, echo, err := evalBuild(w, opt)
	if err != nil {
		tb.Fatalf("build %s/%s: %v", w.name, opt.name, err)
	}
	for i := 1; i <= turns; i++ {
		if w.factEvery > 0 && i%w.factEvery == 0 {
			res.FactsPlanted++
		}
		before := len(root.snapshot())
		err := evalTurn(ctx, r, "s", evalUserText(i, w.userLen, w.factEvery))
		switch {
		case err == nil:
		case errors.Is(err, errEvalContextTooLong):
		case errors.Is(err, compaction.ErrCompaction):
			res.CompactionErrors++
		default:
			tb.Fatalf("%s/%s turn %d: %v", w.name, opt.name, i, err)
		}
		failed := false
		for _, p := range root.snapshot()[before:] {
			failed = failed || p.failed
		}
		if failed {
			res.FailedTurns++
			if res.FirstOverflowTurn == 0 {
				res.FirstOverflowTurn = i
			}
		} else {
			res.LastOKTurn = i
		}
	}
	st := evalStats(root.snapshot())
	res.ModelCalls, res.OKCalls, res.PeakPromptChars = st.calls, st.okCalls, st.peak
	res.PromptChars, res.UncachedChars, res.CachedChars = st.prompt, st.uncached, st.cached
	res.OutputChars = st.okCalls * w.replyLen
	res.LastOKTurnCall = st.lastOKCall
	lastOK := st.lastOK
	for _, n := range nodes {
		ns := evalStats(n.snapshot())
		res.NodeOKCalls += ns.okCalls
		res.NodePromptChars += ns.prompt
		res.NodePeakPrompt = max(res.NodePeakPrompt, ns.peak)
		res.NodeUncached += ns.uncached
		res.NodeCached += ns.cached
		res.NodeOutputChars += ns.okCalls * w.replyLen
	}
	if res.NodeOKCalls > 0 {
		res.NodePromptPer = float64(res.NodePromptChars) / float64(res.NodeOKCalls)
	}
	if res.OKCalls > 0 {
		res.PromptCharsPerCall = float64(res.PromptChars) / float64(res.OKCalls)
		res.UncachedPerCall = float64(res.UncachedChars) / float64(res.OKCalls)
	}
	if res.PromptChars > 0 {
		res.PrefixReusePct = 100 * float64(res.CachedChars) / float64(res.PromptChars)
	}
	final := root.last()
	res.FinalPromptChars = final.chars
	res.FactsInFinal = len(evalUniqueFacts(strings.Join(final.contents, "\n")))
	res.FactsKept = len(evalUniqueFacts(strings.Join(lastOK.contents, "\n")))
	if res.FactsPlanted > 0 {
		res.FactsKeptPct = 100 * float64(res.FactsKept) / float64(res.FactsPlanted)
	}
	if w.factEvery > 0 {
		res.FactsByLastOK = res.LastOKTurn / w.factEvery
		if res.FactsByLastOK > 0 {
			res.FactsReachablePct = 100 * float64(res.FactsKept) / float64(res.FactsByLastOK)
		}
	}
	switch {
	case summ != nil:
		res.SummarizerCalls, res.SummarizerInChars, res.SummarizerOutChars = summ.stats()
	case echo != nil:
		res.SummarizerCalls, res.SummarizerInChars, res.SummarizerOutChars = echo.stats()
	}
	res.RawEventsEnd = evalRawEvents(ctx, svc, "eval_app", "s")
	return res
}

// TestEvalCompaction is the compaction suite. ADKEVAL_COMPACTION=1 runs it.
// ADKEVAL_WORKLOADS and ADKEVAL_OPTIONS filter; ADKEVAL_TURNS_<WORKLOAD>
// overrides the turn count.
func TestEvalCompaction(t *testing.T) {
	evalSkipUnless(t, "ADKEVAL_COMPACTION")
	for _, w := range evalWorkloads {
		if !evalOnly("ADKEVAL_WORKLOADS", w.name) {
			continue
		}
		for _, name := range w.options {
			if !evalOnly("ADKEVAL_OPTIONS", name) {
				continue
			}
			opt := evalOptions[name]
			t.Run(w.name+"/"+name, func(t *testing.T) {
				t.Parallel()
				res := evalRun(t.Context(), t, w, opt, evalTurnsFor(w, false))
				evalEmit(t, res)
			})
		}
	}
}

// BenchmarkEvalCompaction is the compaction-bench suite: each iteration runs
// a whole fresh session, so ns/op and allocs/op are per session of
// benchTurn turns. The deterministic metrics are reported per session too.
func BenchmarkEvalCompaction(b *testing.B) {
	for _, w := range evalWorkloads {
		if !evalOnly("ADKEVAL_WORKLOADS", w.name) || w.noBench {
			continue
		}
		for _, name := range w.options {
			if !evalOnly("ADKEVAL_OPTIONS", name) {
				continue
			}
			opt := evalOptions[name]
			turns := evalTurnsFor(w, true)
			b.Run(fmt.Sprintf("%s/%s/turns=%d", w.name, name, turns), func(b *testing.B) {
				b.ReportAllocs()
				var res evalResult
				for b.Loop() {
					res = evalRun(b.Context(), b, w, opt, turns)
				}
				b.ReportMetric(res.PromptCharsPerCall, "prompt-chars/call")
				b.ReportMetric(float64(res.PeakPromptChars), "peak-prompt-chars")
				b.ReportMetric(res.UncachedPerCall, "uncached-chars/call")
				b.ReportMetric(res.PrefixReusePct, "prefix-reuse-%")
				b.ReportMetric(float64(res.SummarizerCalls), "summ-calls")
				b.ReportMetric(float64(res.SummarizerInChars), "summ-in-chars")
				b.ReportMetric(float64(res.FactsKept), "facts-kept")
				b.ReportMetric(float64(res.FailedTurns), "failed-turns")
				b.ReportMetric(float64(res.RawEventsEnd), "raw-events")
			})
		}
	}
}
