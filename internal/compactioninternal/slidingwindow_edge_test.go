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
	"fmt"
	"os"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/session"
)

// simulateTurns appends turns events built by turn, running at most one
// sliding-window compaction after each, the way the runner does. It returns the
// stored stream, the number of summaries written, and the raw events left
// uncovered at the end, in total and on the root branch.
func simulateTurns(t *testing.T, turns, interval int, turn func(i, ts int) []*session.Event) (all []*session.Event, summaries, raw, rootRaw int) {
	t.Helper()
	ts := 0
	for i := 1; i <= turns; i++ {
		evs := turn(i, ts)
		ts += len(evs)
		all = append(all, evs...)
		w := selectSlidingWindow(all, interval, 0)
		if len(w) == 0 {
			continue
		}
		summary, err := newSummaryEvent(w, all, genai.NewContentFromText("summary", "model"), nil)
		if err != nil {
			t.Fatalf("turn %d: newSummaryEvent() error = %v", i, err)
		}
		summaries++
		ts++
		summary.ID = fmt.Sprintf("s%d", summaries)
		summary.InvocationID = fmt.Sprintf("e-compaction-%d", summaries)
		summary.Timestamp = at(ts)
		all = append(all, summary)
	}
	for _, ev := range Apply(all) {
		if !hasCompaction(ev) {
			raw++
			if ev.Branch == "" {
				rootRaw++
			}
		}
	}
	return all, summaries, raw, rootRaw
}

// TestSWEdgeBranchSegmentsOutpaceCompaction: a window is cut at the first
// branch change, and the runner compacts once per turn, so a turn that spans
// several branches (a workflow fanning out to parallel nodes) leaves more
// uncovered events behind than one compaction removes.
func TestSWEdgeBranchSegmentsOutpaceCompaction(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	const turns, interval = 40, 2
	branchedTurn := func(i, ts int) []*session.Event {
		inv := fmt.Sprintf("inv%d", i)
		child := func(id string, n int) *session.Event {
			ev := modelTextEvent(id, inv, ts+n, "branch work")
			ev.Branch = "wf.node_a"
			return ev
		}
		other := func(id string, n int) *session.Event {
			ev := modelTextEvent(id, inv, ts+n, "branch work")
			ev.Branch = "wf.node_b"
			return ev
		}
		return []*session.Event{
			textEvent(inv+"-q", inv, ts+1, "question"),
			child(inv+"-a", 2),
			other(inv+"-b", 3),
			modelTextEvent(inv+"-r", inv, ts+4, "answer"),
		}
	}
	plainTurn := func(i, ts int) []*session.Event {
		inv := fmt.Sprintf("inv%d", i)
		return []*session.Event{
			textEvent(inv+"-q", inv, ts+1, "question"),
			modelTextEvent(inv+"-a", inv, ts+2, "work"),
			modelTextEvent(inv+"-b", inv, ts+3, "work"),
			modelTextEvent(inv+"-r", inv, ts+4, "answer"),
		}
	}

	_, plainSummaries, plainRaw, _ := simulateTurns(t, turns, interval, plainTurn)
	_, branchSummaries, branchRaw, rootRaw := simulateTurns(t, turns, interval, branchedTurn)
	t.Logf("%d turns of 4 events, interval %d: single branch -> %d summaries, %d raw events left; three branch segments per turn -> %d summaries, %d raw events left (%d of them on the root branch)",
		turns, interval, plainSummaries, plainRaw, branchSummaries, branchRaw, rootRaw)

	// One interval's worth of turns is the most that should stay raw.
	if limit := interval * 4; branchRaw > limit {
		t.Errorf("%d raw events left uncovered after %d branched turns, want at most %d: compaction falls behind", branchRaw, turns, limit)
	}
}

// TestSWEdgePendingConfirmationAtHead: a tool confirmation left unanswered at
// the head of the window must not stop later turns from being compacted.
func TestSWEdgePendingConfirmationAtHead(t *testing.T) {
	t.Parallel()
	skipUnlessEdgeRepro(t)

	const turns, interval = 20, 2
	_, summaries, raw, _ := simulateTurns(t, turns, interval, func(i, ts int) []*session.Event {
		inv := fmt.Sprintf("inv%d", i)
		if i == 1 {
			return []*session.Event{
				textEvent(inv+"-q", inv, ts+1, "question"),
				confirmationEvent(inv+"-confirm", inv, ts+2, "c-pending"),
			}
		}
		return []*session.Event{
			textEvent(inv+"-q", inv, ts+1, "question"),
			modelTextEvent(inv+"-r", inv, ts+2, "answer"),
		}
	})
	t.Logf("pending confirmation in turn 1, %d turns: %d summaries, %d raw events left", turns, summaries, raw)
	if summaries == 0 {
		t.Fatal("no compaction happened after a pending confirmation")
	}
	// The pending turn stays raw (2 events), plus at most one interval of turns.
	if limit := 2 + interval*2; raw > limit {
		t.Errorf("%d raw events left, want at most %d", raw, limit)
	}
	// The blocked turn should not spend a slot of every later interval.
	if limit := (turns - 1) / interval; summaries > limit {
		t.Errorf("%d summaries for %d compactable turns at interval %d, want at most %d: the pending turn shortens every interval",
			summaries, turns-1, interval, limit)
	}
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
