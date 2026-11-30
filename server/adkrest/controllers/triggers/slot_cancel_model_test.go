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

package triggers_test

import (
	"context"
	"iter"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest/controllers/triggers"
	"google.golang.org/adk/v2/session"
)

// ctxModel fails with the context's error once it is canceled, as an HTTP
// model client does, and otherwise answers.
type ctxModel struct{ calls, canceled atomic.Int32 }

func (*ctxModel) Name() string                     { return "ctx-model" }
func (*ctxModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *ctxModel) GenerateContent(ctx context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.calls.Add(1)
		if err := ctx.Err(); err != nil {
			m.canceled.Add(1)
			yield(nil, err)
			return
		}
		yield(&model.LLMResponse{Content: genai.NewContentFromText("ok", "model")}, nil)
	}
}

// TestCanceledDeliveryWithContextAwareModel: what a delivery canceled while
// queued does once a slot frees, with an LLM agent whose model honors its
// context and the in-memory session service.
func TestCanceledDeliveryWithContextAwareModel(t *testing.T) {
	holderStarted := make(chan struct{})
	release := make(chan struct{})
	holder := funcAgent(t, "holder-app", func() error {
		close(holderStarted)
		<-release
		return nil
	})
	m := &ctxModel{}
	queued, err := llmagent.New(llmagent.Config{Name: "queued-app", Model: m})
	if err != nil {
		t.Fatal(err)
	}
	ss := session.InMemoryService()
	h := slotHandlers[0]
	serve := triggers.NewPubSubController(ss, multiLoader(t, holder, queued), nil, nil, runner.PluginConfig{}, triggers.TriggerConfig{
		MaxConcurrentRuns: 1, MaxRetries: 3, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond,
	}).PubSubTriggerHandler

	var wg sync.WaitGroup
	wg.Go(func() { serve(httptest.NewRecorder(), h.request(t, "holder-app")) })
	<-holderStarted
	req := h.request(t, "queued-app")
	ctx, cancel := context.WithCancel(req.Context())
	rr := httptest.NewRecorder()
	wg.Go(func() { serve(rr, req.WithContext(ctx)) })
	time.Sleep(50 * time.Millisecond)
	cancel()
	time.Sleep(200 * time.Millisecond)
	close(release)
	wg.Wait()

	list, err := ss.List(t.Context(), &session.ListRequest{AppName: "queued-app", UserID: "test-sub"})
	if err != nil {
		t.Fatal(err)
	}
	events := 0
	for _, s := range list.Sessions {
		events += s.Events().Len()
	}
	t.Logf("status %d, sessions created %d, events stored %d, model calls %d (on a canceled context %d)",
		rr.Code, len(list.Sessions), events, m.calls.Load(), m.canceled.Load())
}
