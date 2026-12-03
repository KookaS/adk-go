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

package runnerbench

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"runtime"
	"runtime/metrics"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// These benchmarks measure what the framework itself costs per agent turn, with
// the model replaced by an in-process fake so that nothing but ADK code is on
// the clock. A turn is the common tool-using shape: the user asks, the model
// calls a tool, the tool answers, the model replies. That is two model calls,
// one tool call and the session writes in between.
//
// Production servers spend most of a turn waiting on the model, so the numbers
// that decide what a deployment pays for are CPU per turn (BenchmarkRunTurn)
// and the memory each invocation keeps alive while it waits
// (BenchmarkInFlightInvocationMemory). Compare runs with benchstat rather than
// reading absolute values, which depend on the machine:
//
//	go test ./benchmarks/runnerbench -run '^$' -bench 'RunTurn|InFlightInvocation' -cpu 1 -count 10 > new.txt
//	benchstat old.txt new.txt
//
// ns/op is wall time. With -cpu 1 the garbage collector shares the one P with
// the turn, so wall time approximates the CPU a turn costs; with more Ps the
// collector runs on the others and ns/op understates CPU.

const benchFinalAnswer = "done"

// benchModel plays both model calls of a turn. It is stateless, so concurrent
// invocations can share it: a request whose last content carries a function
// response gets the final answer, and any other request gets a tool call.
//
// When block is non-nil, the tool-call request first sends on arrived and then
// waits for block to close, which holds the invocation at the point where a
// real one waits on the network.
type benchModel struct {
	model.LLM
	arrived chan<- struct{}
	block   <-chan struct{}
}

func (m *benchModel) Name() string { return "bench-mock" }

func (m *benchModel) GenerateContent(ctx context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if lastContentHasFunctionResponse(req) {
			yield(&model.LLMResponse{
				Content:      genai.NewContentFromText(benchFinalAnswer, genai.RoleModel),
				FinishReason: genai.FinishReasonStop,
			}, nil)
			return
		}
		if m.block != nil {
			m.arrived <- struct{}{}
			select {
			case <-m.block:
			case <-ctx.Done():
				yield(nil, ctx.Err())
				return
			}
		}
		yield(&model.LLMResponse{
			Content: &genai.Content{
				Role: genai.RoleModel,
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
					Name: "lookup",
					Args: map[string]any{"query": "weather in Warsaw"},
				}}},
			},
		}, nil)
	}
}

func lastContentHasFunctionResponse(req *model.LLMRequest) bool {
	if len(req.Contents) == 0 {
		return false
	}
	for _, p := range req.Contents[len(req.Contents)-1].Parts {
		if p.FunctionResponse != nil {
			return true
		}
	}
	return false
}

type lookupArgs struct {
	Query string `json:"query"`
}

type lookupResult struct {
	Answer string `json:"answer"`
}

func newBenchRunner(b *testing.B, m model.LLM) (*runner.Runner, session.Service) {
	b.Helper()
	lookup, err := functiontool.New(functiontool.Config{Name: "lookup", Description: "Looks up a fact."},
		func(ctx agent.Context, in lookupArgs) (lookupResult, error) {
			return lookupResult{Answer: "sunny, 21C"}, nil
		})
	if err != nil {
		b.Fatalf("functiontool.New() failed: %v", err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name:        "assistant",
		Model:       m,
		Instruction: "Answer the user's question, using the lookup tool when you need a fact.",
		Tools:       []tool.Tool{lookup},
	})
	if err != nil {
		b.Fatalf("llmagent.New() failed: %v", err)
	}
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "bench",
		Agent:             a,
		SessionService:    svc,
		AutoCreateSession: true,
	})
	if err != nil {
		b.Fatalf("runner.New() failed: %v", err)
	}
	return r, svc
}

// runBenchTurn drives one turn to completion and returns the text of its last
// event, so a benchmark can confirm it measured a whole turn and not an early
// error.
func runBenchTurn(ctx context.Context, r *runner.Runner, sessionID string) (string, error) {
	msg := genai.NewContentFromText("What's the weather in Warsaw?", genai.RoleUser)
	var last string
	for ev, err := range r.Run(ctx, "u", sessionID, msg, agent.RunConfig{}) {
		if err != nil {
			return "", err
		}
		if ev.Content != nil && len(ev.Content.Parts) > 0 {
			last = ev.Content.Parts[0].Text
		}
	}
	return last, nil
}

// BenchmarkRunTurn reports the cost of whole conversations of n turns in a fresh
// session; divide by n for the cost of one turn. Later turns cost more than the
// first because each request carries the history before it, so n=1 is the floor
// and n=10 shows how that grows. Each op also creates and deletes its session.
func BenchmarkRunTurn(b *testing.B) {
	for _, turns := range []int{1, 10} {
		b.Run(fmt.Sprintf("turns=%d", turns), func(b *testing.B) {
			r, svc := newBenchRunner(b, &benchModel{})
			ctx := b.Context()
			b.ReportAllocs()
			i := 0
			for b.Loop() {
				sid := fmt.Sprintf("s%d", i)
				i++
				for range turns {
					got, err := runBenchTurn(ctx, r, sid)
					if err != nil {
						b.Fatalf("Run() failed: %v", err)
					}
					if got != benchFinalAnswer {
						b.Fatalf("last event text = %q, want %q", got, benchFinalAnswer)
					}
				}
				if err := svc.Delete(ctx, &session.DeleteRequest{AppName: "bench", UserID: "u", SessionID: sid}); err != nil {
					b.Fatalf("Delete() failed: %v", err)
				}
			}
		})
	}
}

// BenchmarkInFlightInvocationMemory reports what one invocation keeps alive
// while it waits on its first model call: heap bytes, bytes of goroutine stack
// in use, and goroutines. It parks inflight invocations inside the fake model,
// forces a collection, and divides the growth over a baseline taken just before
// they started. Multiplying the figures by the number of invocations a server
// has in flight gives the memory ADK holds on that server.
//
// The figures include the goroutine that drives each invocation, which stands
// in for a server's request handler, and the in-memory session store's copy of
// each session, which a server backed by a database does not hold in process.
// Ignore ns/op: it times runner construction, forced collections and goroutine
// start-up, not anything a deployment pays for.
func BenchmarkInFlightInvocationMemory(b *testing.B) {
	const inflight = 200
	// Measure once and discard the result, so that every reported iteration
	// starts from a process whose pools and caches are already warm.
	measureInFlight(b, inflight)
	var heap, stack, goroutines float64
	for b.Loop() {
		m := measureInFlight(b, inflight)
		heap += m.heap
		stack += m.stack
		goroutines += m.goroutines
	}
	n := float64(b.N)
	b.ReportMetric(heap/n, "heap-B/inflight")
	b.ReportMetric(stack/n, "stack-B/inflight")
	b.ReportMetric(goroutines/n, "goroutines/inflight")
}

type inFlightMemory struct {
	heap, stack, goroutines float64
}

// stackInUseMetric is the stack the last collection scanned, which is the stack
// goroutines were actually using. runtime.MemStats.StackInuse would also count
// spans still holding stacks of goroutines that have exited.
const stackInUseMetric = "/gc/scan/stack:bytes"

func measureInFlight(b *testing.B, inflight int) inFlightMemory {
	b.Helper()
	arrived := make(chan struct{}, inflight)
	block := make(chan struct{})
	r, _ := newBenchRunner(b, &benchModel{arrived: arrived, block: block})
	ctx := b.Context()

	before := readMemory()

	// An invocation that ends before reaching the model never sends on
	// arrived, so it reports on failed instead, and the wait below cannot hang.
	failed := make(chan error, inflight)
	var wg sync.WaitGroup
	for i := range inflight {
		wg.Go(func() {
			got, err := runBenchTurn(ctx, r, fmt.Sprintf("s%d", i))
			select {
			case <-block:
			default:
				if err == nil {
					err = errors.New("invocation finished without waiting on the model")
				}
			}
			if err == nil && got != benchFinalAnswer {
				err = fmt.Errorf("last event text = %q, want %q", got, benchFinalAnswer)
			}
			if err != nil {
				failed <- err
			}
		})
	}
	for range inflight {
		select {
		case <-arrived:
		case err := <-failed:
			close(block)
			wg.Wait()
			b.Fatalf("invocation failed: %v", err)
		}
	}
	during := readMemory()
	close(block)
	wg.Wait()
	select {
	case err := <-failed:
		b.Fatalf("invocation failed after the model call: %v", err)
	default:
	}

	per := func(after, before uint64) float64 {
		return float64(int64(after)-int64(before)) / float64(inflight)
	}
	return inFlightMemory{
		heap:       per(during.heap, before.heap),
		stack:      per(during.stack, before.stack),
		goroutines: per(during.goroutines, before.goroutines),
	}
}

type memorySample struct {
	heap, stack, goroutines uint64
}

// readMemory collects twice before sampling: objects with finalizers and the
// sync.Pool victim cache survive the first collection.
func readMemory() memorySample {
	runtime.GC()
	runtime.GC()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	sample := []metrics.Sample{{Name: stackInUseMetric}}
	metrics.Read(sample)
	return memorySample{
		heap:       ms.HeapAlloc,
		stack:      sample[0].Value.Uint64(),
		goroutines: uint64(runtime.NumGoroutine()),
	}
}
