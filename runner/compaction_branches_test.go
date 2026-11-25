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
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/compactioninternal"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// newFanOutRunner builds a root that plans, runs node_a and node_b, and
// answers, every turn. With parallel set the two nodes run under a parallel
// agent, which puts each on its own branch, so a turn spans three branch
// scopes; without it every event is on the root branch.
func newFanOutRunner(t *testing.T, parallel bool, cfg *compaction.Config) (*Runner, session.Service, *scriptedModel) {
	t.Helper()
	rootModel := &scriptedModel{replyFmt: "root reply %d"}
	llm := func(name string, m *scriptedModel) agent.Agent {
		a, err := llmagent.New(llmagent.Config{Name: name, Model: m})
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	middle := []agent.Agent{
		llm("node_a", &scriptedModel{replyFmt: "node a reply %d"}),
		llm("node_b", &scriptedModel{replyFmt: "node b reply %d"}),
	}
	if parallel {
		fan, err := parallelagent.New(parallelagent.Config{AgentConfig: agent.Config{Name: "fan", SubAgents: middle}})
		if err != nil {
			t.Fatal(err)
		}
		middle = []agent.Agent{fan}
	}
	subs := append([]agent.Agent{llm("planner", rootModel)}, middle...)
	subs = append(subs, llm("answer", rootModel))
	root, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "flow", SubAgents: subs}})
	if err != nil {
		t.Fatal(err)
	}
	svc := session.InMemoryService()
	r, err := New(Config{AppName: "compaction_app", Agent: root, SessionService: svc, AutoCreateSession: true, Compaction: cfg})
	if err != nil {
		t.Fatal(err)
	}
	return r, svc, rootModel
}

// rawEventsIn counts the events of sess that prompt assembly would still
// present raw, because no stored summary stands in for them.
func rawEventsIn(sess session.Session) int {
	var all []*session.Event
	for ev := range sess.Events().All() {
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

// TestSlidingWindowKeepsUpWithParallelBranches pins that sliding-window
// compaction keeps up with a workflow that fans out to parallel nodes.
//
// A summary covers one branch scope, and the runner stored one summary per
// turn, so a turn spanning three scopes left more uncovered events behind
// than one summary removed. Measured over 40 turns at interval 2: 39 summaries
// and 136 raw events left, against 0 for the same agents on one branch, and a
// root prompt of 17,741 characters against 2,014.
func TestSlidingWindowKeepsUpWithParallelBranches(t *testing.T) {
	t.Parallel()

	const (
		turns    = 40
		interval = 2
		// user, planner, node_a, node_b, answer
		eventsPerTurn = 5
		// root, fan.node_a, fan.node_b
		scopes = 3
	)
	run := func(t *testing.T, parallel bool) (summarizer *recordingSummarizer, maxRaw, lastRaw, promptChars int) {
		summarizer = &recordingSummarizer{summary: "summary"}
		r, svc, rootModel := newFanOutRunner(t, parallel, &compaction.Config{CompactionInterval: interval, Summarizer: summarizer})
		for i := 1; i <= turns; i++ {
			drain(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText(fmt.Sprintf("question %d", i), genai.RoleUser), agent.RunConfig{}))
			lastRaw = rawEventsIn(getSession(t, svc, "u", "s"))
			maxRaw = max(maxRaw, lastRaw)
		}
		return summarizer, maxRaw, lastRaw, len(promptText(rootModel.lastPrompt()))
	}

	plain, _, plainRaw, plainPrompt := run(t, false)
	fanned, maxRaw, fannedRaw, fannedPrompt := run(t, true)
	t.Logf("%d turns, interval %d: one branch: %d summarizer calls, %d raw events left, root prompt %d chars; "+
		"parallel nodes: %d calls, %d raw events left (at most %d), root prompt %d chars",
		turns, interval, plain.calls(), plainRaw, plainPrompt, fanned.calls(), fannedRaw, maxRaw, fannedPrompt)

	// What a single-branch agent leaves raw: at most one interval of turns
	// waiting for the next compaction.
	if limit := interval * eventsPerTurn; maxRaw > limit {
		t.Errorf("up to %d events were left raw across %d turns with parallel nodes, want at most %d: compaction falls behind", maxRaw, turns, limit)
	}
	// One summary per scope per interval. Summarizing each piece between two
	// scope changes on its own also keeps up, at twice the calls, with each
	// summary standing in for one or two events.
	if limit := turns / interval * scopes; fanned.calls() > limit {
		t.Errorf("%d summarizer calls over %d turns, want at most %d (one per scope per interval)", fanned.calls(), turns, limit)
	}

	// A summary is visible wherever its scope is, so one mixing scopes would
	// show a node's work to its sibling.
	scopeOf := map[string]string{"user": "root", "planner": "root", "answer": "root", "node_a": "node_a", "node_b": "node_b"}
	for i, authors := range fanned.windows {
		for _, a := range authors {
			if scopeOf[a] != scopeOf[authors[0]] {
				t.Errorf("summary %d covers events from more than one branch: %v", i+1, authors)
				break
			}
		}
	}
}

// TestSlidingWindowPassesAreBounded pins the cap on the summaries one
// invocation stores, on both entry points: an LLM agent root runs through the
// node runtime, any other root through the agent path.
//
// A plugin may rewrite a summary's record, and one that leaves it covering
// nothing makes every pass select the same window again. Without the cap that
// is a summarizer call after another at the end of the turn, for as long as
// the plugin keeps doing it.
func TestSlidingWindowPassesAreBounded(t *testing.T) {
	t.Parallel()

	for _, kind := range []string{"llm", "sequential"} {
		t.Run(kind, func(t *testing.T) {
			t.Parallel()
			m := &scriptedModel{replyFmt: "reply %d"}
			root, err := llmagent.New(llmagent.Config{Name: "assistant", Model: m})
			if err != nil {
				t.Fatal(err)
			}
			if kind == "sequential" {
				root, err = sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "sequence", SubAgents: []agent.Agent{root}}})
				if err != nil {
					t.Fatal(err)
				}
			}

			// Rewrites a few more summaries than the cap allows, then leaves
			// them alone, so an uncapped loop ends too and the test reports a
			// count rather than hanging.
			rewritten := 0
			p, err := plugin.New(plugin.Config{
				Name: "empty-range",
				OnEventCallback: func(_ agent.InvocationContext, ev *session.Event) (*session.Event, error) {
					if ev.Actions.Compaction == nil || rewritten >= maxSlidingWindowPasses+3 {
						return nil, nil
					}
					rewritten++
					out := *ev
					rec := *ev.Actions.Compaction
					rec.StartTimestamp, rec.EndTimestamp = time.Unix(1, 0), time.Unix(1, 0)
					out.Actions.Compaction = &rec
					return &out, nil
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			summarizer := &recordingSummarizer{summary: "summary"}
			svc := session.InMemoryService()
			r, err := New(Config{
				AppName: "compaction_app", Agent: root, SessionService: svc, AutoCreateSession: true,
				PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{p}},
				Compaction:   &compaction.Config{CompactionInterval: 2, Summarizer: summarizer},
			})
			if err != nil {
				t.Fatal(err)
			}

			drain(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText("q1", genai.RoleUser), agent.RunConfig{}))
			drain(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText("q2", genai.RoleUser), agent.RunConfig{}))
			if got := summarizer.calls(); got != maxSlidingWindowPasses {
				t.Errorf("one turn made %d summarizer calls while every summary covered nothing, want the cap of %d", got, maxSlidingWindowPasses)
			}
		})
	}
}
