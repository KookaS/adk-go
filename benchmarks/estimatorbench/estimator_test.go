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

// Benchmarks of the token estimate that tail-retention compaction makes before
// every model call to decide whether to compact.

package estimatorbench

import (
	"context"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/agent/compactionctx"
	"google.golang.org/adk/v2/internal/compactioninternal"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

type evalNopModel struct{ model.LLM }

type evalCountingSummarizer struct{ calls int }

func (s *evalCountingSummarizer) SummarizeEvents(context.Context, []*session.Event) (compaction.SummarizeResult, error) {
	s.calls++
	return compaction.SummarizeResult{Content: genai.NewContentFromText("SUMMARY", "model")}, nil
}

// evalFixture stores n exchanges of textChars chars. Each answer carries usage
// when it is non-nil.
func evalFixture(tb testing.TB, ctx context.Context, n, textChars int, usage *genai.GenerateContentResponseUsageMetadata) (session.Service, session.Session) {
	svc := session.InMemoryService()
	created, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		tb.Fatal(err)
	}
	sess := created.Session
	text := strings.Repeat("x", textChars)
	base := time.Unix(1, 0)
	add := func(author string, role genai.Role, body string, at time.Duration, u *genai.GenerateContentResponseUsageMetadata) {
		ev := session.NewEvent(ctx, "inv")
		ev.Author = author
		ev.Timestamp = base.Add(at)
		ev.LLMResponse.Content = genai.NewContentFromText(body, role)
		ev.LLMResponse.UsageMetadata = u
		if err := svc.AppendEvent(ctx, sess, ev); err != nil {
			tb.Fatal(err)
		}
	}
	for i := range n {
		add("user", "user", text, time.Duration(2*i)*time.Second, nil)
		add("assistant", "model", text, time.Duration(2*i+1)*time.Second, usage)
	}
	return svc, sess
}

// evalRunProcessor runs CompactionRequestProcessor once.
func evalRunProcessor(tb testing.TB, ctx context.Context, svc session.Service, sess session.Session, req *model.LLMRequest, cfg *compaction.Config) {
	cctx := compactionctx.ToContext(ctx, compactionctx.New(cfg, svc))
	a, err := llmagent.New(llmagent.Config{Name: "assistant", Model: &evalNopModel{}})
	if err != nil {
		tb.Fatal(err)
	}
	ictx := icontext.NewInvocationContext(cctx, icontext.InvocationContextParams{Agent: a, Session: sess})
	for _, err := range llminternal.CompactionRequestProcessor(ictx, req, &llminternal.Flow{}) {
		if err != nil {
			tb.Fatalf("CompactionRequestProcessor() error = %v", err)
		}
	}
}

// BenchmarkEvalEstimator measures one CompactionRequestProcessor call that
// decides not to compact, so ns/op and allocs/op are the estimator's cost per
// model call. usage=none takes the whole-history estimate path, usage=reported
// adds the reported count to the events after it.
func BenchmarkEvalEstimator(b *testing.B) {
	for _, exchanges := range []int{10, 100, 1000} {
		for _, reported := range []bool{false, true} {
			name := fmt.Sprintf("exchanges=%d/usage=none", exchanges)
			var usage *genai.GenerateContentResponseUsageMetadata
			if reported {
				name = fmt.Sprintf("exchanges=%d/usage=reported", exchanges)
				usage = &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 100}
			}
			b.Run(name, func(b *testing.B) {
				ctx := b.Context()
				svc, sess := evalFixture(b, ctx, exchanges, 200, usage)
				req := &model.LLMRequest{Config: &genai.GenerateContentConfig{}}
				summ := &evalCountingSummarizer{}
				cfg := &compaction.Config{TokenThreshold: math.MaxInt32, EventRetentionSize: 2, Summarizer: summ}
				b.ReportAllocs()
				for b.Loop() {
					evalRunProcessor(b, ctx, svc, sess, req, cfg)
				}
				if summ.calls > 0 {
					b.Fatalf("summarizer called %d times, want 0: the benchmark must measure the no-compaction path", summ.calls)
				}
			})
		}
	}
}

// BenchmarkEvalEstimatorContents measures the contents-only token estimate
// on the same history, without the request processor around it.
func BenchmarkEvalEstimatorContents(b *testing.B) {
	for _, exchanges := range []int{10, 100, 1000} {
		b.Run(fmt.Sprintf("exchanges=%d", exchanges), func(b *testing.B) {
			contents := make([]*genai.Content, 0, 2*exchanges)
			text := strings.Repeat("x", 200)
			for range exchanges {
				contents = append(contents, genai.NewContentFromText(text, "user"), genai.NewContentFromText(text, "model"))
			}
			b.ReportAllocs()
			for b.Loop() {
				_ = compactioninternal.EstimateTokensFromContents(contents)
			}
		})
	}
}
