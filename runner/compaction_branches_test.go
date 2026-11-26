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
	"fmt"
	"slices"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/compactioninternal"
	"google.golang.org/adk/v2/model"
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
// root prompt of 6,444 characters against 710.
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

	// One branch: one summary per interval and nothing left raw, since 40
	// turns is a whole number of intervals.
	if want := turns / interval; plain.calls() != want {
		t.Errorf("one branch: %d summarizer calls over %d turns, want %d", plain.calls(), turns, want)
	}
	if plainRaw != 0 {
		t.Errorf("one branch: %d events left raw, want 0", plainRaw)
	}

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

// seedSession creates session "s" for user "u" holding events, so a test can
// start from history the runner did not write.
func seedSession(t *testing.T, svc session.Service, events []*session.Event) {
	t.Helper()
	resp, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "compaction_app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatal(err)
	}
	for _, ev := range events {
		if err := svc.AppendEvent(t.Context(), resp.Session, ev); err != nil {
			t.Fatal(err)
		}
	}
}

// seededEvent is a text event from author, written by the user when author is
// "user" and by the model otherwise.
func seededEvent(id, invocationID, author, branch string, at time.Time) *session.Event {
	role := genai.RoleModel
	if author == "user" {
		role = genai.RoleUser
	}
	return &session.Event{
		ID: id, InvocationID: invocationID, Author: author, Branch: branch, Timestamp: at,
		LLMResponse: model.LLMResponse{Content: genai.NewContentFromText(id, genai.Role(role))},
	}
}

// newPassesRunner builds a runner whose root is an LLM agent, or for
// "sequential" a sequential agent around one, so a test covers both entry
// points: an LLM agent root runs through the node runtime, any other root
// through the agent path.
func newPassesRunner(t *testing.T, kind string, plugins []*plugin.Plugin, cfg *compaction.Config) (*Runner, session.Service) {
	t.Helper()
	root, err := llmagent.New(llmagent.Config{Name: "assistant", Model: &scriptedModel{replyFmt: "reply %d"}})
	if err != nil {
		t.Fatal(err)
	}
	if kind == "sequential" {
		root, err = sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "sequence", SubAgents: []agent.Agent{root}}})
		if err != nil {
			t.Fatal(err)
		}
	}
	svc := session.InMemoryService()
	r, err := New(Config{
		AppName: "compaction_app", Agent: root, SessionService: svc, AutoCreateSession: true,
		PluginConfig: PluginConfig{Plugins: plugins},
		Compaction:   cfg,
	})
	if err != nil {
		t.Fatal(err)
	}
	return r, svc
}

// TestSlidingWindowPassesAreBounded pins the cap on the summaries one
// invocation stores, on both entry points, when every pass makes progress.
//
// A backlog of single-turn invocations at interval 1 needs one pass each, so
// one turn drains at most the cap and leaves the rest for later turns.
func TestSlidingWindowPassesAreBounded(t *testing.T) {
	t.Parallel()

	for _, kind := range []string{"llm", "sequential"} {
		t.Run(kind, func(t *testing.T) {
			t.Parallel()
			summarizer := &recordingSummarizer{summary: "summary"}
			r, svc := newPassesRunner(t, kind, nil, &compaction.Config{CompactionInterval: 1, Summarizer: summarizer})
			base := time.Now().Add(-time.Hour)
			var backlog []*session.Event
			for i := range 12 {
				inv := fmt.Sprintf("old-%d", i)
				backlog = append(backlog,
					seededEvent(inv+"-q", inv, "user", "", base.Add(time.Duration(2*i)*time.Second)),
					seededEvent(inv+"-a", inv, "assistant", "", base.Add(time.Duration(2*i+1)*time.Second)))
			}
			seedSession(t, svc, backlog)

			drain(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText("q", genai.RoleUser), agent.RunConfig{}))
			if got := summarizer.calls(); got != 8 {
				t.Errorf("one turn over a backlog of 13 invocations made %d summarizer calls, want the cap of 8", got)
			}
		})
	}
}

// TestSlidingWindowStopsWhenAPassMakesNoProgress pins that the runner stops
// repeating passes once a stored summary covered nothing new, on both entry
// points.
//
// A plugin may rewrite a summary's record, and one that leaves it covering
// nothing makes every pass select the same window again. Without the check
// that costs every pass of every turn, a summarizer call after another at the
// end of Run.
func TestSlidingWindowStopsWhenAPassMakesNoProgress(t *testing.T) {
	t.Parallel()

	for _, kind := range []string{"llm", "sequential"} {
		t.Run(kind, func(t *testing.T) {
			t.Parallel()
			p, err := plugin.New(plugin.Config{
				Name: "empty-range",
				OnEventCallback: func(_ agent.InvocationContext, ev *session.Event) (*session.Event, error) {
					if ev.Actions.Compaction == nil {
						return nil, nil
					}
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
			r, _ := newPassesRunner(t, kind, []*plugin.Plugin{p}, &compaction.Config{CompactionInterval: 2, Summarizer: summarizer})

			drain(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText("q1", genai.RoleUser), agent.RunConfig{}))
			drain(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText("q2", genai.RoleUser), agent.RunConfig{}))
			if got := summarizer.calls(); got != 1 {
				t.Errorf("one turn made %d summarizer calls while every summary covered nothing, want 1", got)
			}
		})
	}
}

// numberedSummarizer is a recordingSummarizer whose every summary has
// different text, so two summaries never read as corrections of each other.
type numberedSummarizer struct{ recordingSummarizer }

func (s *numberedSummarizer) SummarizeEvents(ctx context.Context, events []*session.Event) (compaction.SummarizeResult, error) {
	res, err := s.recordingSummarizer.SummarizeEvents(ctx, events)
	if err == nil {
		res.Content = genai.NewContentFromText(fmt.Sprintf("summary %d", s.calls()), "model")
	}
	return res, err
}

// TestSlidingWindowKeepsCompactingPastSameRangeScopes pins, through
// Runner.Run, that summaries of two scopes over one exact range both stand,
// so compaction goes on for the rest of the session.
//
// Two invocations on different branches whose first and last events share
// timestamps produce such summaries. Each one evicted the other as a
// re-summarization of its range, so both scopes counted as new for ever,
// pinned the start and end of every window, and from then on each turn left
// two more events raw.
func TestSlidingWindowKeepsCompactingPastSameRangeScopes(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name       string
		kind       string
		summarizer interface {
			compaction.Summarizer
			calls() int
		}
	}{
		{"llm different text", "llm", &numberedSummarizer{}},
		{"llm same text", "llm", &recordingSummarizer{summary: "summary"}},
		{"sequential different text", "sequential", &numberedSummarizer{}},
		{"sequential same text", "sequential", &recordingSummarizer{summary: "summary"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			r, svc := newPassesRunner(t, tc.kind, nil, &compaction.Config{CompactionInterval: 2, Summarizer: tc.summarizer})
			base := time.Now().Add(-time.Hour).Truncate(time.Microsecond)
			sec := func(n int) time.Time { return base.Add(time.Duration(n) * time.Second) }
			seedSession(t, svc, []*session.Event{
				seededEvent("a1", "invA", "user", "", sec(1)),
				seededEvent("b1", "invB", "node_b", "fan.b", sec(1)),
				seededEvent("a2", "invA", "assistant", "", sec(2)),
				seededEvent("b2", "invB", "node_b", "fan.b", sec(2)),
				seededEvent("h1", "invB", "node_h", "fan.h", sec(3)),
				seededEvent("h2", "invB", "node_h", "fan.h", sec(4)),
			})

			var raws []int
			for turn := 1; turn <= 6; turn++ {
				drain(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText(fmt.Sprintf("q%d", turn), genai.RoleUser), agent.RunConfig{}))
				raws = append(raws, rawEventsIn(getSession(t, svc, "u", "s")))
			}
			t.Logf("raw events after each turn: %v, %d summarizer calls", raws, tc.summarizer.calls())
			// At interval 2 a turn is left raw until the next one joins it, so
			// a session that keeps compacting never holds more than the two
			// events of one waiting turn.
			for turn, raw := range raws {
				if raw > 2 {
					t.Errorf("turn %d left %d events raw, want at most 2: compaction stopped (raw per turn %v)", turn+1, raw, raws)
					break
				}
			}
		})
	}
}

// TestSlidingWindowMovesPastEventsTiedAcrossBranches pins, through
// Runner.Run, that two events of one invocation on different branches at the
// same instant neither cost a summarizer call per pass nor stop later turns
// from being compacted.
//
// A hole is keyed by invocation and timestamp, so the summary of either event
// names the other as a hole and excludes itself with it. Every pass then chose
// the same window again: 8 summarizer calls per turn, and every later turn
// left raw. The SQL backend stores microseconds, so parallel nodes writing
// within one produce exactly this history.
func TestSlidingWindowMovesPastEventsTiedAcrossBranches(t *testing.T) {
	t.Parallel()

	for _, kind := range []string{"llm", "sequential"} {
		t.Run(kind, func(t *testing.T) {
			t.Parallel()
			summarizer := &recordingSummarizer{summary: "summary"}
			r, svc := newPassesRunner(t, kind, nil, &compaction.Config{CompactionInterval: 1, Summarizer: summarizer})
			base := time.Now().Add(-time.Hour).Truncate(time.Microsecond)
			seedSession(t, svc, []*session.Event{
				seededEvent("q0", "inv0", "user", "", base),
				seededEvent("n0", "inv0", "node_a", "fan.node_a", base.Add(time.Second)),
				seededEvent("a0", "inv0", "assistant", "", base.Add(time.Second)),
			})

			before := 0
			for turn := 1; turn <= 3; turn++ {
				drain(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText(fmt.Sprintf("q%d", turn), genai.RoleUser), agent.RunConfig{}))
				calls := summarizer.calls() - before
				before = summarizer.calls()
				raw := rawEventsIn(getSession(t, svc, "u", "s"))
				t.Logf("turn %d: %d summarizer calls, %d raw events", turn, calls, raw)
				// Turn 1 summarizes the seeded invocation's root question and
				// the turn itself; later turns only themselves.
				if want := map[bool]int{true: 2, false: 1}[turn == 1]; calls != want {
					t.Errorf("turn %d made %d summarizer calls, want %d", turn, calls, want)
				}
				// The tied pair stays raw, visible rather than lost; everything
				// else is summarized.
				if raw != 2 {
					t.Errorf("turn %d left %d events raw, want only the 2 tied events", turn, raw)
				}
			}
			// The first summary holds the seeded question alone: neither tied
			// event is offered to a window.
			summarizer.mu.Lock()
			first := summarizer.windows[0]
			summarizer.mu.Unlock()
			if !slices.Equal(first, []string{"user"}) {
				t.Errorf("first summary covered events by %v, want only the seeded question [user]", first)
			}
		})
	}
}

// TestSlidingWindowKeepsTiedExchangesWhole pins, through Runner.Run, that a
// tool exchange holding an event no scoped summary can cover, one tied with
// another scope or one whose partner sits on another scope, stays raw whole,
// and that compaction goes on past it. It has a row for every shape that an
// earlier pairing rule split.
//
// With parallel branches reusing one call ID while both calls are open,
// pairing one call per response crossed the two exchanges: branch a's response
// took branch b's call, so it was summarized while its own call stayed raw,
// and branch b's call, uncovered but not kept raw, held the seeded invocation
// new for ever. At interval 1 every window then ended there, could not
// summarize the open call, and later turns made no summarizer call at all. A
// response with no invocation ID that was left out of pairing was summarized
// the same way while its tied call stayed raw.
func TestSlidingWindowKeepsTiedExchangesWhole(t *testing.T) {
	t.Parallel()

	call := func(ev *session.Event, id string) *session.Event {
		ev.Content = &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: id, Name: "tool"}}}}
		return ev
	}
	response := func(ev *session.Event, id string) *session.Event {
		ev.Content = &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: id, Name: "tool"}}}}
		return ev
	}
	longRunning := func(ev *session.Event) *session.Event {
		ev.LongRunningToolIDs = []string{ev.Content.Parts[0].FunctionCall.ID}
		return ev
	}
	base := time.Now().Add(-time.Hour).Truncate(time.Microsecond)
	sec := func(n int) time.Time { return base.Add(time.Duration(n) * time.Second) }
	for _, tc := range []struct {
		name string
		seed func() []*session.Event
		// wantRaw is the tied event and the exchanges kept raw with it.
		wantRaw int
	}{
		{
			name: "parallel branches reusing an open call ID",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					call(seededEvent("cA", "inv0", "node_a", "fan.a", sec(2)), "call_0"),
					seededEvent("nX", "inv0", "node_x", "fan.x", sec(2)),
					call(seededEvent("cB", "inv0", "node_b", "fan.b", sec(3)), "call_0"),
					response(seededEvent("rA", "inv0", "node_a", "fan.a", sec(4)), "call_0"),
					response(seededEvent("rB", "inv0", "node_b", "fan.b", sec(5)), "call_0"),
					seededEvent("aA", "inv0", "node_a", "fan.a", sec(6)),
				}
			},
			wantRaw: 5,
		},
		{
			name: "response with no invocation ID",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					call(seededEvent("c0", "inv0", "assistant", "", sec(2)), "call_0"),
					seededEvent("n0", "inv0", "node_a", "fan.a", sec(2)),
					response(seededEvent("r0", "", "assistant", "", sec(3)), "call_0"),
					seededEvent("a0", "inv0", "assistant", "", sec(4)),
				}
			},
			wantRaw: 3,
		},
		{
			// rA answers both open calls and cC reopens call_0 before rB
			// arrives. Linking rB to cC alone left cB raw without its answer
			// and uncovered, so every later turn made no summarizer call.
			name: "ID reopened before a late response",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					call(seededEvent("cA", "inv0", "node_a", "fan.a", sec(2)), "call_0"),
					call(seededEvent("cB", "inv0", "node_b", "fan.b", sec(3)), "call_0"),
					response(seededEvent("rA", "inv0", "node_a", "fan.a", sec(4)), "call_0"),
					call(seededEvent("cC", "inv0", "node_c", "fan.c", sec(5)), "call_0"),
					seededEvent("nX", "inv0", "node_x", "fan.x", sec(5)),
					response(seededEvent("rB", "inv0", "node_b", "fan.b", sec(6)), "call_0"),
					response(seededEvent("rC", "inv0", "node_c", "fan.c", sec(7)), "call_0"),
					seededEvent("aA", "inv0", "node_a", "fan.a", sec(8)),
				}
			},
			wantRaw: 7,
		},
		{
			name: "ID reopened before a late response, one scope",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					call(seededEvent("cA", "inv0", "assistant", "", sec(2)), "call_0"),
					seededEvent("nX", "inv0", "node_x", "fan.x", sec(2)),
					call(seededEvent("cB", "inv0", "assistant", "", sec(3)), "call_0"),
					response(seededEvent("rA", "inv0", "assistant", "", sec(4)), "call_0"),
					call(seededEvent("cC", "inv0", "assistant", "", sec(5)), "call_0"),
					response(seededEvent("rB", "inv0", "assistant", "", sec(6)), "call_0"),
					response(seededEvent("rC", "inv0", "assistant", "", sec(7)), "call_0"),
					seededEvent("a0", "inv0", "assistant", "", sec(8)),
				}
			},
			wantRaw: 7,
		},
		{
			name: "branch reuses an ID before the other branch's response",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					call(seededEvent("cA", "inv0", "node_a", "fan.a", sec(2)), "call_0"),
					call(seededEvent("cB", "inv0", "node_b", "fan.b", sec(3)), "call_0"),
					seededEvent("nX", "inv0", "node_x", "fan.x", sec(3)),
					response(seededEvent("rA", "inv0", "node_a", "fan.a", sec(4)), "call_0"),
					call(seededEvent("cA2", "inv0", "node_a", "fan.a", sec(5)), "call_0"),
					response(seededEvent("rB", "inv0", "node_b", "fan.b", sec(6)), "call_0"),
					response(seededEvent("rA2", "inv0", "node_a", "fan.a", sec(7)), "call_0"),
					seededEvent("aA", "inv0", "node_a", "fan.a", sec(8)),
				}
			},
			wantRaw: 7,
		},
		{
			// A graph workflow's input request carries the node's branch and
			// its answer the root's branch "". Summarizing the answer alone
			// left the request raw and uncovered, and later turns made no
			// summarizer call.
			name: "call and response on different scopes, untied",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					longRunning(call(seededEvent("c", "inv0", "node", "wf@1", sec(2)), "req_1")),
					response(seededEvent("r", "inv0", "user", "", sec(3)), "req_1"),
					seededEvent("a", "inv0", "node", "wf@1", sec(4)),
				}
			},
			wantRaw: 2,
		},
		{
			name: "reused call ID in a later turn",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					call(seededEvent("c0", "inv0", "assistant", "", sec(2)), "x"),
					seededEvent("n0", "inv0", "node_a", "fan.a", sec(2)),
					response(seededEvent("r0", "inv0", "assistant", "", sec(3)), "x"),
					seededEvent("q1", "inv1", "user", "", sec(4)),
					call(seededEvent("c1", "inv1", "assistant", "", sec(5)), "x"),
					response(seededEvent("r1", "inv1", "assistant", "", sec(6)), "x"),
					seededEvent("a1", "inv1", "assistant", "", sec(7)),
				}
			},
			wantRaw: 3,
		},
		{
			name: "tied long-running call",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					longRunning(call(seededEvent("c", "inv0", "assistant", "", sec(2)), "lr")),
					seededEvent("n0", "inv0", "node_a", "fan.a", sec(2)),
					response(seededEvent("p", "inv0", "assistant", "", sec(3)), "lr"),
					seededEvent("a0", "inv0", "assistant", "", sec(4)),
					response(seededEvent("r", "inv1", "assistant", "", sec(5)), "lr"),
					seededEvent("a1", "inv1", "assistant", "", sec(6)),
				}
			},
			wantRaw: 4,
		},
		{
			name: "long-running call's final result after another turn reuses the ID",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					longRunning(call(seededEvent("c", "inv0", "assistant", "", sec(2)), "call_0")),
					seededEvent("n0", "inv0", "node_a", "fan.a", sec(2)),
					response(seededEvent("p", "inv0", "assistant", "", sec(3)), "call_0"),
					seededEvent("q1", "inv1", "user", "", sec(4)),
					call(seededEvent("c2", "inv1", "assistant", "", sec(5)), "call_0"),
					response(seededEvent("r2", "inv1", "assistant", "", sec(6)), "call_0"),
					response(seededEvent("r", "inv2", "assistant", "", sec(7)), "call_0"),
					seededEvent("a2", "inv2", "assistant", "", sec(8)),
				}
			},
			wantRaw: 6,
		},
		{
			name: "two open calls sharing an ID",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					call(seededEvent("c0", "inv0", "assistant", "", sec(2)), "x"),
					seededEvent("n0", "inv0", "node_a", "fan.a", sec(2)),
					call(seededEvent("c1", "inv0", "assistant", "", sec(3)), "x"),
					response(seededEvent("r", "inv0", "assistant", "", sec(4)), "x"),
					seededEvent("a0", "inv0", "assistant", "", sec(5)),
				}
			},
			wantRaw: 4,
		},
		{
			// The node's exchange is already summarized when a second answer
			// to its call arrives on branch "". Keeping r raw left an answer
			// with no call, which prompt assembly drops, and no summary held
			// it either.
			name: "response on another scope to an already summarized call",
			seed: func() []*session.Event {
				summary := seededEvent("s0", "e-compaction-0", "user", "wf@1", sec(5))
				summary.Content = nil
				summary.Actions.Compaction = &session.EventCompaction{
					StartTimestamp:   sec(2),
					EndTimestamp:     sec(4),
					CompactedContent: genai.NewContentFromText("summary of the node's exchange", genai.RoleModel),
				}
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					call(seededEvent("c", "inv0", "node", "wf@1", sec(2)), "t_1"),
					response(seededEvent("p", "inv0", "node", "wf@1", sec(3)), "t_1"),
					seededEvent("a0", "inv0", "node", "wf@1", sec(4)),
					summary,
					response(seededEvent("r", "inv1", "user", "", sec(6)), "t_1"),
					seededEvent("a1", "inv1", "assistant", "", sec(7)),
				}
			},
			wantRaw: 0,
		},
		{
			// The documented exception: no response can be matched to a call
			// with no ID, so the response is summarized and only the call and
			// the event tied with it stay raw.
			name: "tied call with no ID",
			seed: func() []*session.Event {
				return []*session.Event{
					seededEvent("q0", "inv0", "user", "", sec(1)),
					call(seededEvent("c", "inv0", "assistant", "", sec(2)), ""),
					seededEvent("n0", "inv0", "node_a", "fan.a", sec(2)),
					response(seededEvent("r", "inv0", "assistant", "", sec(3)), ""),
					seededEvent("a0", "inv0", "assistant", "", sec(4)),
				}
			},
			wantRaw: 2,
		},
	} {
		for _, kind := range []string{"llm", "sequential"} {
			t.Run(tc.name+"/"+kind, func(t *testing.T) {
				t.Parallel()
				summarizer := &recordingSummarizer{summary: "summary"}
				r, svc := newPassesRunner(t, kind, nil, &compaction.Config{CompactionInterval: 1, Summarizer: summarizer})
				seedSession(t, svc, tc.seed())

				before := 0
				for turn := 1; turn <= 3; turn++ {
					drain(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText(fmt.Sprintf("q%d", turn), genai.RoleUser), agent.RunConfig{}))
					calls := summarizer.calls() - before
					before = summarizer.calls()
					raw := rawEventsIn(getSession(t, svc, "u", "s"))
					t.Logf("turn %d: %d summarizer calls, %d raw events", turn, calls, raw)
					if calls == 0 {
						t.Errorf("turn %d made no summarizer call: compaction stopped", turn)
					}
					if raw != tc.wantRaw {
						t.Errorf("turn %d left %d events raw, want only the %d of the tied exchanges", turn, raw, tc.wantRaw)
					}
				}
			})
		}
	}
}
